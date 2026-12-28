# Run FlashWeave (Tackmann et al. 2019, Cell Systems) on the comparison data sets.
#
# Usage:
#   julia --project=benchmarks/comparators/julia benchmarks/comparators/julia/run_flashweave.jl \
#       <data folder> <output folder>
#
# For each data set folder holding counts.tsv and env.tsv, FlashWeave runs twice in
# its "sensitive, homogeneous" mode (the one recommended for small, mostly non-zero
# tables): once with env.tsv as meta-variables and once without. The edge lists go
# to <output>/flashweave_raw/<dataset>_meta.edgelist and _nometa.edgelist; collect
# them with flashweave_calls.py. Timings go to <output>/timings_flashweave.tsv.

using FlashWeave

function main(data_dir::AbstractString, out_dir::AbstractString)
    raw = joinpath(out_dir, "flashweave_raw")
    mkpath(raw)
    timings = ["method\tdataset\tseconds"]
    for name in sort(readdir(data_dir))
        folder = joinpath(data_dir, name)
        isdir(folder) || continue
        counts = joinpath(folder, "counts.tsv")
        isfile(counts) || continue
        env = joinpath(folder, "env.tsv")
        for (label, meta) in (("meta", env), ("nometa", nothing))
            start = time()
            result = learn_network(counts, meta; sensitive=true, heterogeneous=false,
                                   verbose=false)
            seconds = round(time() - start; digits=2)
            save_network(joinpath(raw, "$(name)_$(label).edgelist"), result)
            push!(timings, "flashweave_$(label)\t$(name)\t$(seconds)")
            println(rpad("flashweave_$(label)", 22), rpad(name, 22), seconds, " s")
            flush(stdout)
        end
    end
    open(joinpath(out_dir, "timings_flashweave.tsv"), "w") do io
        println(io, join(timings, "\n"))
    end
end

main(ARGS[1], ARGS[2])
