# Research scripts

Scripts used to build and evaluate the model, in the order they were run. They were written for Google Colab
(Drive paths such as `/drive/MyDrive/...`); adjust the paths to run elsewhere.

| File | What it does |
|---|---|
| 01_train_clean_split.py | ConvNeXt-Base training with a proper train/validation/test split |
| 02_gradcam.py | Grad-CAM heatmaps and test predictions |
| 03_find_duplicates.py | Perceptual-hash search for duplicate and leaked images, plus calibration |
| 04_verify_duplicates.py | Stricter pixel-correlation check; confirmed copies and label conflicts |
| 05_clean_and_retrain.py | Removes duplicates and leaked copies, then retrains on the clean data (05b: Kaggle version) |
| 06_evaluate_saved_model.py | Final evaluation of the saved checkpoint on the clean test set |
| 07_calibration_abstain.py | Calibration analysis and the abstain (refer-to-human) rule |
| 08_build_knowledge_base.py | Chunks the literature review and builds the FAISS index |
| 09_improve_retrieval.py | Compares chunking and embedding setups with a small retrieval benchmark |
| 10_agent_prototype.py | LangGraph agent prototype (notebook version) |
| 11_run_in_colab.py | Runs the web app from Colab with a temporary public link |

Chronology matters: the first run (before cleaning) reported 96.4%. Scripts 03 and 04 found that the dataset contains
duplicate images shared between its training and test folders; the final, honest numbers come from script 05 onward.
