suppressPackageStartupMessages({
  library(curatedMetagenomicData)
  library(SummarizedExperiment)
})
args <- commandArgs(trailingOnly = TRUE)
out <- args[1]
study <- "HMP_2019_ibdmdb"
meta <- sampleMetadata[sampleMetadata$study_name == study, ]
meta <- meta[, colSums(!is.na(meta)) > 0]
write.table(meta, file.path(out, "sample_metadata.tsv"), sep = "\t", quote = FALSE, row.names = FALSE)
cat("samples in metadata:", nrow(meta), "\n")
ra <- curatedMetagenomicData(paste0(study, ".relative_abundance"), dryrun = FALSE, counts = TRUE)[[1]]
cnt <- assay(ra)
write.table(data.frame(taxon = rownames(cnt), cnt, check.names = FALSE),
            file.path(out, "species_counts.tsv"), sep = "\t", quote = FALSE, row.names = FALSE)
cat("species x samples:", dim(cnt), "\n")
pa <- curatedMetagenomicData(paste0(study, ".pathway_abundance"), dryrun = FALSE)[[1]]
pw <- assay(pa)
cat("pathways x samples:", dim(pw), "\n")
cat("stratified rows:", sum(grepl("\\|", rownames(pw))), "\n")
write.table(data.frame(pathway = rownames(pw), as.matrix(pw), check.names = FALSE),
            file.path(out, "pathway_abundance.tsv"), sep = "\t", quote = FALSE, row.names = FALSE)
cat("DONE\n")
