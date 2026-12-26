# Evaluation and limitations

Run `python evaluate_model.py` from the project directory after installing requirements. It checks the one-to-one User_ID merge, constructs the same model features as the application, removes exact model-feature/target duplicate rows before splitting, and reports train and test MAE and R² for the current Random Forest model. Split: 80/20, random_state=1; model random_state=42.

A local run with scikit-learn 1.8.0 found 15,000 unique joined User_ID records and 14,999 distinct feature/target rows. The 11,999/3,000 split achieved test MAE 5.23 kcal and R² 0.984; training MAE was 4.97 kcal and R² 0.986. Exact feature/target overlap between these partitions was zero. Results may differ with dependency versions. The previous 15,000-row evaluation had one exact feature/target duplicate across the split, so it should not be described as duplicate-free.

A single random holdout does not rule out other leakage, selection effects, overfitting, bias or poor performance on different populations. Dataset origin and real-world generalization have not been independently verified. Heart rate and body temperature are workout-time inputs; these results do not imply the model predicts workout calories before exercise. The estimate is educational and is not medical advice or a validated individual measurement.
