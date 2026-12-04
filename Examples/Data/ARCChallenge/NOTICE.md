# ARC-Challenge data notice

ARC (AI2 Reasoning Challenge), Clark et al. (2018), supplied through Allen Institute for AI's [allenai/ai2_arc dataset](https://huggingface.co/datasets/allenai/ai2_arc), revision `210d026faf9955653af8916fad021475a3f00453`. Authors credited by its card: Peter Clark, Isaac Cowhey, Oren Etzioni, Tushar Khot, Ashish Sabharwal, Carissa Schoenick and Oyvind Tafjord. Paper: *Think you have Solved Question Answering? Try ARC, the AI2 Reasoning Challenge* (2018), arXiv:1803.05457v1.

The dataset card declares [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/); the full legal text is retained in LICENSE.txt. These data files and Koda's derived selection remain under those declared terms, separately from Koda's MIT source code. The card's detailed licensing section is incomplete; underlying question ownership has not been independently verified.

Changes: mechanical Parquet-to-JSON conversion; first 16 validation and first 64 test records in original row order, excluding any exact question text already selected (validation first). Text, choices, original labels, answers and order are unchanged. Split and zero-based original row index accompany each question. provenance.json records source hashes, conversion tooling, exact selection, exclusions and the resulting benchmark file hash. Selection was frozen before model evaluation. This is a derived fixed subset, not a full ARC score; no model-training contamination assessment was performed.

The offline benchmark needs no Python or Parquet reader. Research conversion used existing Python/PyArrow only once; its method and verified full-source JSONL hashes are in Research/Specs/arc-dataset.md. No dataset implementation code was adopted. No endorsement by the authors is implied.
