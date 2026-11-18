# NRGR

*Generation Isn’t Always Helpful: Generation-Noise Robust Framework for Interactive Image Retrieval*.

NRGR studies interactive image retrieval when a diffusion-generated illustration includes details the user never supplied. Its fusion module separates the part of the generated-image representation already explained by the dialogue and learns how much complementary visual evidence to use. See [the implementation of the combiner](naof.py).

![NRGR retrieval framework](assets/framework.png)

## Prepare the inputs

- **Encoder and tokenizer.** Obtain the BEiT-3 base retrieval checkpoint (`beit3_base_itc_patch16_224.pth`) and SentencePiece tokenizer (`beit3.spm`) from [Microsoft BEiT-3](https://github.com/microsoft/unilm/tree/master/beit3#pretrained-models). The defaults in [nrgr_config.py](nrgr_config.py) look under `beit3/model/`.
- **Training pairs.** The project lists [GA-VisDial](https://drive.google.com/drive/folders/1JhXEoeiuwKNsVlm6LdJXFcbxYMcaJTw6?usp=sharing) as its diffusion-augmented training set. [The loader](dataset_nrgr.py) expects each record to contain an `img` path and a `dialog` list. It reads generated images from `round<r>/train-<target_stem>_<r>.jpg`.
- **Evaluation.** Prepare the candidate images, candidate-list JSON, dialogue JSON and generated query images for the same benchmark. Validation images use `<query_index>_<round>.jpg`. The supported research benchmarks draw on [VisDial](https://visualdialog.org/), [ChatIR](https://github.com/levymsn/ChatIR) and [PlugIR](https://github.com/Saehyung-Lee/PlugIR).

## Evaluate retrieval

The standalone evaluator has its own `CONFIG` in [eval.py](eval.py). Set `queries_path`, `corpus_path`, `generated_image_dir`, the checkpoint and tokenizer paths before launching. Its checked-in configuration points to a PlugIR dialogue file and an example experiment checkpoint. Use cache paths specific to the checkpoint, corpus and generated images.

With the [environment dependencies](requirements.txt) and data prepared, expose the bundled BEiT-3 modules on the Python import path from the repository root:

```bash
PYTHONPATH="$PWD/beit3${PYTHONPATH:+:$PYTHONPATH}" python eval.py
```

The standalone evaluator compares text-only, generated-image-only and fixed-weight DAR scores. It reports Hits@10 across eleven dialogue lengths. Evaluation of the learned fusion module instead depends on the training and validation sources described below. It loads a BEiT-3 retrieval checkpoint. The project-specific fine-tuned checkpoint has no download link in this release.

## Training source

[train.py](train.py) contains the training loop, [nrgr_config.py](nrgr_config.py) records the experiment settings and [naof.py](naof.py) defines the fusion model. The checked-in trainer imports modules named `combiner`, `my_dataset`, `my_utils`, `metric_loss` and `beit3_config`, which are absent under those names. The released loader also reads `Config.train_diffusion_image_dir`, a field absent from the checked-in configuration. A fresh clone needs the matching training modules and settings before it can reproduce a training run.

The code was released on May 6, 2026. The project credits BEiT-3 for the retrieval backbone, VisDial for the source dialogues, and ChatIR and PlugIR for benchmark protocols. The authors described the project as MIT-licensed in the original release.
