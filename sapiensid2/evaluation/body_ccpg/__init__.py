# CCPG evaluation protocol ported from OpenGait (https://github.com/ShiqiYu/OpenGait, commit f754f6f).
# OpenGait states that its code is for academic purposes only and may not be used commercially.
# Kept isolated in this sub-package; see NOTICE in this folder and THIRD_PARTY_NOTICES.md.
# CCPG eval: cosine distance on L2-normalized embeddings (same convention as other body datasets).
# Sequences load via body_ccpg.dataset.CCPGSequenceDataset + DataLoader (parallel I/O/transform).
