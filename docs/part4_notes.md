# Part IV notes (Parnian)

This branch is based on partI-fixes.

Ext1 (pretrained backbone): same recipe and folds as Part I, but ResNet-18 starts from ImageNet weights
(train_pretrained.py, notebook 20). All 5 folds are trained. Models are in the ext1-models release
(seeds 300-304), logs in outputs/ext1_runs. Validation accuracy went from about 76% (scratch) to about 87%.

Next: notebook 21 scores the Part I and Ext1 models on all colour groups, including purple ink and the other
chart colours from the paper. isic-cli stopped working, so fetch_extra_ood.py downloads those images straight
from the ISIC API. The new Part I scores go to separate folders, so outputs/part1 isn't changed. After that,
ext1_compare.py compares the gaps. Ext2 comes next.
