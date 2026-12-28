#!/bin/bash
set -euo pipefail
cd /work
mkdir -p emp
[ -f emp-paired-end-sequences.qza ] || {
  cp /data/forward.fastq.gz /data/reverse.fastq.gz /data/barcodes.fastq.gz emp/
  qiime tools import --type EMPPairedEndSequences --input-path emp --output-path emp-paired-end-sequences.qza
}
[ -f demux.qza ] || qiime demux emp-paired --m-barcodes-file /data/sample-metadata.tsv \
  --m-barcodes-column barcode-sequence --p-rev-comp-mapping-barcodes \
  --i-seqs emp-paired-end-sequences.qza --o-per-sample-sequences demux.qza \
  --o-error-correction-details demux-details.qza
[ -f table.qza ] || qiime dada2 denoise-paired --i-demultiplexed-seqs demux.qza \
  --p-trim-left-f 13 --p-trim-left-r 13 --p-trunc-len-f 150 --p-trunc-len-r 150 \
  --p-n-threads 4 --o-table table.qza --o-representative-sequences rep-seqs.qza \
  --o-denoising-stats denoising-stats.qza --o-base-transition-stats base-transition-stats.qza
[ -f taxonomy.qza ] || qiime feature-classifier classify-sklearn \
  --i-classifier /data/gg-13-8-99-515-806-nb-classifier.qza --i-reads rep-seqs.qza \
  --p-n-jobs 4 --o-classification taxonomy.qza
[ -f table-1000.qza ] || qiime feature-table filter-samples --i-table table.qza \
  --p-min-frequency 1000 --o-filtered-table table-1000.qza
[ -d denoising-stats ] || qiime tools export --input-path denoising-stats.qza --output-path denoising-stats
time qiime microtriad network --i-tables table-1000.qza --i-taxonomy taxonomy.qza \
  --m-metadata-file /data/sample-metadata.tsv \
  --p-condition-on elevation ph --p-block site-name \
  --p-gradient elevation --p-sensitivity --p-n-jobs -1 \
  --o-visualization microtriad-network.qzv --verbose
rm -rf microtriad-network && qiime tools export --input-path microtriad-network.qzv --output-path microtriad-network
# two tables: features split by phylum, as two "domains" (checks the list input)
[ -f actino.qza ] || qiime taxa filter-table --i-table table-1000.qza --i-taxonomy taxonomy.qza \
  --p-include p__Actinobacteria --o-filtered-table actino.qza
[ -f others.qza ] || qiime taxa filter-table --i-table table-1000.qza --i-taxonomy taxonomy.qza \
  --p-exclude p__Actinobacteria --o-filtered-table others.qza
qiime microtriad network --i-tables actino.qza others.qza --p-domains actino others \
  --i-taxonomy taxonomy.qza --m-metadata-file /data/sample-metadata.tsv \
  --p-condition-on elevation ph --p-n-subsamples 20 --p-fdr-null-sets 0 --p-n-jobs -1 \
  --o-visualization microtriad-two-tables.qzv
echo DONE
