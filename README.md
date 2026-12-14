# ReadMe

The condition 0-1 files in `data/diagnosis` are sliced text files. The first row is the English sensor names. Each following row is time plus the 26 channels.

The transfer files are preprocessed window features. Each row is one window, and the first row is the English feature names.

- `data/diagnosis`: condition 0-1 slices used by anomaly detection, fault diagnosis, multimodal fusion, and acoustic-channel experiments
- `data/transfer/source`: preprocessed source features, condition 0-1
- `data/transfer/target`: preprocessed target features, condition 0-2

Anomaly detection, fault diagnosis, multimodal fusion, and acoustic-channel experiments read the same condition 0-1 files. Transfer learning uses source condition 0-1 and target condition 0-2. `rpm.txt` in each transfer folder records the class speed used in the run log.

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
