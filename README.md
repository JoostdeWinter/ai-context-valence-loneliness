# ai-context-valence-loneliness
Python pipeline for generating controlled social scenes and assessing perceived valence and loneliness with AI models


This script runs an image generation and rating experiment. For each of six scenes (a living room, cafe, university interior, campus, park, and station hall, counterbalanced for the sex of the depicted person and their left/right position), it uses OpenAI `gpt-image-2` to create one neutral baseline image and then 16 edited versions of it that vary the person's facial expression, the climate of the setting, an added salient object, background clutter, and the presence of other people who either include or exclude them. The edited images are then scored by Gemini 2.5 Flash, which rates the target person on two bipolar 0–100 scales (valence and loneliness), each built from 10 adjectives presented in random order, with 60 calls per scale per image. Scores are aggregated per call to give means, standard deviations, and 95% confidence intervals, and the whole procedure is repeated over five independent runs. Output goes to a timestamped folder holding the PNGs, labelled image grids, per-scene and per-run statistics, raw per-call JSON, and token and cost logs for both APIs.


Co-workers: Baraah Baryhe, Jenna Pfeifer, Dimitra Dodou, Yke Bauke Eisma

Faculty of Mechanical Engineering, Delft University of Technology, The Netherlands

This work is made possible through funding received from the Dutch Research Council (NWO) Loneliness grant (grant number NWA.1572.21.012).

## Licence

All files are released under the MIT licence (see `LICENSE`).
