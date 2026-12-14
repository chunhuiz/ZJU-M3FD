# ReadMe

This repository provides the experimental scripts used in our study, covering anomaly detection, fault diagnosis, transfer learning, multimodal fusion, and the impact of different numbers of acoustic channels. The corresponding experimental results and performance comparisons are presented in [Supplementary Materials.pdf]

The dataset is not publicly available at this stage. The dataset will be made publicly available upon publication of the associated paper. The following sections describe the expected data structure, input formats, and execution procedures for each experiment.

## Anomaly detection

```text
cd "Anomaly Detection"
python main_AEanomaly.py
python main_LSTM_AD.py
python main_DeepSVDD.py
python main_DAGMM.py
python main_GNNAD.py
python main_ECOD.py
python main_COPOD.py
python main_INPformer.py
python main_INPformer.py --ablation
```

`--variant` can be `all`, `without_vibration`, or `without_acoustic`.

## Fault diagnosis

```text
cd "Fault Diagnosis"
python main_DNN.py
python main_AE.py
python main_GAN.py
python main_Stationary.py
python main_PatchTST.py
python main_DLinear.py
python main_ETSformer.py
python main_FEDformer.py
python main_Autoformer.py
python main_TimesNet.py
python main_LightTS.py
```

`--variant` uses the same three choices as anomaly detection.

## Transfer learning

```text
cd "Transfer learning"
python main_DNN.py
python main_DANN.py
python main_CORAL.py
python main_CDAN.py
python main_DAAN.py
python main_ADDA.py
python main_RTN.py
python main_DSAN.py
python main_TFFN.py
```

The default run covers all variables, without acoustic, and without vibration. To run one setting:

```text
python main_DANN.py --variants all
```

## Multimodal fusion

```text
cd "Multi-modal Fusion"
python main_Stationary_fusion.py
python main_PatchTST_fusion.py
python main_DLinear_fusion.py
python main_ETSformer_fusion.py
python main_FEDformer_fusion.py
python main_Autoformer_fusion.py
python main_TimesNet_fusion.py
python main_LightTS_fusion.py
```

## Acoustic channels

```text
cd "different acoustic channels"
python main_TimesNet.py
python main_LightTS.py
python main_Autoformer.py
python main_DLinear.py
python main_LSTM_AD.py
python main_DeepSVDD.py
python main_INPformer.py
```

The default run uses 1, 3, and 9 microphones. To run selected counts:

```text
python main_TimesNet.py --configs 1,3
```
