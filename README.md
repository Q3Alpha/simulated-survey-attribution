# When Does a Simulated Population Reproduce a Survey Experiment?

Code, prompts and simulated outputs for the paper

> Syed Asif Johan and Md. Hirok Reza. **When Does a Simulated Population Reproduce a Survey Experiment? Attributing Matches and Mismatches in LLM Replications of Misinformation Corrections.** Social Simulation with LLMs Workshop (Social Sim'27) at AAAI-27, Montréal, 2027. [OpenReview](https://openreview.net/forum?id=0AraCgYLwG)

## What this is

We use a randomized experiment on COVID-19 vaccine misinformation corrections, run in ten countries (Porter, Velez and Wood 2023), as a human answer key. Every human respondent gets one simulated counterpart in the same experimental arm. Then we remove one possible source of agreement at a time (the persona, the prompt wording, the answer-scale direction and the model) to see what actually produces a match or mismatch with the human result. A small networked stage tests what peer interaction adds beyond simply giving the model more text.

Main findings, with two small 4-bit models (Qwen2.5-7B-Instruct, Llama-3.1-8B-Instruct) read through first-token probabilities:
- The mean correction effect ranges from -1.0 to 2.8 times the human effect, depending on wording, scale direction and model. Llama's negative effect is a response-format effect: its raw answer rises in the fact-check arm whichever way the scale runs, and under the base prompt much of its next-token probability falls outside the answer digits.
- Individual-level agreement with people is near zero, and real personas do not beat shuffled ones.
- Across 30 country-by-claim cells, the simulated effect is 2.1 times the human effect and the ranking of cells is not preserved.
- Answer entropy: simulated respondents in a cell barely differ from one another. Qwen is nearly certain (pooled cell entropy 0.43 bits against 1.88 for people); Llama spreads each answer (1.68 bits), so its pooled spread looks human-like without any differences between respondents.
- In the networked stage, unrelated text moves beliefs about as much as isolated self-reading, and peer posts pull agents about 0.3 of the way towards what they read.

## Repository layout

| Folder | Contents |
|---|---|
| `notebooks/` | The GPU notebooks that produced every simulated answer (run on Kaggle or Colab, T4 GPU). |
| `outputs/` | Simulated answers from those notebooks (one row per respondent and claim; one column per run). |
| `analysis/` | `reproduce_paper.py` recomputes every CPU-side number in the paper from `outputs/`; `make_figures.py` rebuilds the figures. |
| `stimuli/` | Notes on the claims and fact-checks shown to the simulated respondents. |
| `data/` | Where to put the human data (not included; see `data/README.md`). |
| `paper/` | LaTeX source, figures and PDF of the camera-ready paper (the appendix with full details is at the end of the PDF). Compiling needs the AAAI-27 author kit (`aaai2027.sty`, `aaai2027.bst`). |

### Notebooks

| Notebook | Paper section | Output file |
|---|---|---|
| `nb2_qwen_persona_attribution.ipynb` | Table 1 (Qwen), persona test | `nb2_qwen_outputs.csv` |
| `nb3_llama_persona_attribution.ipynb` | Table 1 (Llama, prompt A and C) | `nb3_llama_outputs.csv` |
| `nb6_llama_variants.ipynb` | Table 1 (Llama, prompt B); starts from the nb3 runs | `nb6_llama_outputs.csv` (includes all nb3 runs) |
| `nb5_ten_countries.ipynb` | Ten-country test, Table 2 | `nb5_ten_countries_outputs.csv`, `nb5_ten_countries_cells.csv` |
| `nb4_social_stage.ipynb` | Social stage, Table 3, Figure 2 | `nb4_social_stage_outputs.csv` (seeds 0, 1, 2) |
| `nb7_entropy_qwen.ipynb`, `nb7_entropy_llama.ipynb` | Answer entropy (main text and appendix) | `nb7_entropy_*_outputs.csv` |

Column names in the output files follow `{persona}__{prompt}`: persona is `none`, `country`, `real` or `shuffled`; prompt is `A` (base), `B` (reworded) or `C` (reversed scale). Values are the expected rating on the 1–4 scale, recoded so that **higher always means a more accurate belief** (the claims are false). The nb7 files also hold the probability of each digit (`__p1` … `__p4`, as written by the model, before recoding) and the probability mass on the four digits (`__mass`).

## Reproducing the paper

**1. Get the human data** (see `data/README.md`) and unpack it into `data/`.

**2. CPU analysis (minutes, no GPU):**
```bash
pip install -r requirements.txt
python analysis/reproduce_paper.py   # prints all results; writes analysis/results/
python analysis/make_figures.py      # rebuilds Figures 1 and 2
```

**3. Re-running the models (optional, needs a GPU):** open a notebook on Kaggle (GPU T4 x2, Internet on) or Colab (T4), add `kz_multicountry-main.zip` as an input or upload, and run all cells. Llama needs a Hugging Face token with the Llama 3.1 licence accepted, stored as a secret named `HF_TOKEN`. Each notebook saves after every run. Expected run times on a T4: nb2, nb3 and nb6 about 12 minutes per run; nb5 about 35 minutes per run; nb4 about 30 minutes per seed; nb7 about 1.5–2 hours per model. Scoring is deterministic apart from small numerical differences from batched 4-bit inference.

## Data and privacy

The human survey data are **not** redistributed here. They are the public replication files of Porter, Velez and Wood (2023), and must be downloaded from the original source. The files in `outputs/` contain only the respondent key (`caseid`, `geo_country_code`, `issue`, `treatment`) and simulated answers. The analysis script re-attaches the human answers from the original data. The social-stage file contains model-written posts, not human text.

## Notes on the stimuli

The US and India claims, the two global claims and their fact-checks are transcribed from the study's appendix; the fact-checks are condensed to a headline plus the fact-checker's own summary. For the other eight countries, the claims and fact-checks are English translations made with an AI assistant and read by the authors; two claims (France, Nigeria) were videos and are given as text descriptions. See `stimuli/README.md` for details and known inconsistencies in the original materials.

## Citation

```bibtex
@inproceedings{johan2027simulated,
  author    = {Johan, Syed Asif and Reza, Md. Hirok},
  title     = {When Does a Simulated Population Reproduce a Survey Experiment? Attributing Matches and Mismatches in {LLM} Replications of Misinformation Corrections},
  booktitle = {Social Simulation with LLMs Workshop (Social Sim'27) at AAAI-27},
  year      = {2027}
}
```
Please also cite the original experiment:
Porter, E., Velez, Y., and Wood, T. J. (2023). Correcting COVID-19 vaccine misinformation in 10 countries. *Royal Society Open Science*, 10: 221097. https://doi.org/10.1098/rsos.221097

## License

Code: MIT (see `LICENSE`). Simulated outputs, stimuli notes and paper text: CC BY 4.0. The human data keep the license of their original source.

## Contact

Syed Asif Johan (2103033@student.ruet.ac.bd | connect.syedasifjohan@gmail.com), Department of Computer Science and Engineering, Rajshahi University of Engineering and Technology, Bangladesh.
