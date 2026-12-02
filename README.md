# Smart Energy-Saving System Using Multi-Sensor Room Occupancy Detection

CS432 Artificial Intelligence, semester project.

This project predicts whether a room is occupied from cheap sensors (temperature, light, sound level, CO2 and motion) and uses the prediction to switch the AC and lights off when the room is empty. It uses no cameras and records no audio. We compare Random Forest, SVM and KNN, pick the model that stays reliable when a sensor breaks, and estimate the money saved with the official Saudi electricity tariff for 2027.

![Sensor-failure stress test](figures/10_sensor_failure_stress_test.png)

## Main results

| Result | Value |
|---|---|
| F1-score on unseen test days | 0.982 |
| Recall (occupied moments detected) | 100% |
| Occupied readings missed in Leave-One-Day-Out | 0 (simple motion rule: 29) |
| F1 with the motion sensors broken | Random Forest 0.98, motion rule 0.00 |
| Energy saved compared with leaving devices on | 54% |
| Money saved per room per year | about 430 SAR |
| Money saved per year, building with 100 rooms | about 60,000 SAR |

## 1. Problem

AC and lights often stay on in empty offices, classrooms and meeting rooms. In Saudi Arabia the AC is usually the biggest electrical load in a building. One sensor cannot solve this alone: a light sensor misses a person sitting in the dark, a motion sensor misses a person sitting still, and CO2 reacts slowly. We combine all five sensor types in one model.

The task is binary classification: occupied (1) or empty (0). The system targets rooms used for work or sitting. Bedrooms are out of scope, because a sleeping person stays still in the dark for hours.

## 2. Dataset

We use the public Room Occupancy Estimation dataset from the UCI Machine Learning Repository (Singh and Chaudhari, 2018, licence CC BY 4.0). It was recorded in one 6 × 4.6 m room over seven days in December 2017 and January 2018.

| Sensor type | Columns | Unit |
|---|---|---|
| Temperature | S1 to S4 | °C |
| Light | S1 to S4 | lux |
| Sound level | S1 to S4 | volts (no audio is stored) |
| CO2 | S5 level and slope | ppm |
| Motion (PIR) | S6, S7 | 0 or 1 |

The file has 10,129 readings, one every 30 seconds, and the number of people in the room (0 to 3). We turned the count into the target Occupied (count above 0). About 81% of readings are empty.

Preprocessing (notebook 1):

- The data has no missing values or duplicate rows.
- Date and time are not used as features, so the model learns the state of the room and not the recording schedule.
- The split is by day. Training and validation use 22 to 26 December, divided into two folds by day. The test set is 10 to 11 January, which the models never see during training.
- Five extra features summarise the last few minutes of the same day: motion in the last 2, 5 and 15 minutes, the number of motion readings in the last 5 minutes, and the loudest sound in the last 5 minutes.

## 3. Method

| Algorithm | Why we used it |
|---|---|
| Random Forest | Handles features on different scales, learns rules such as "dark but recent motion", and shows which sensors it relies on |
| SVM (RBF kernel) | Finds a wide-margin boundary between occupied and empty; works well with a moderate number of features |
| KNN | Classifies a reading by the most similar past readings; simple, with no assumption about the shape of the boundary |

Hyperparameters were tuned with grid search on the December folds (train on one fold, validate on the other, then swap). The main score is the F1 of the occupied class, with extra attention to recall, because switching the AC off on people is the worst mistake.

The first models (notebook 2) scored 0.99 on December but found only about 40% of the occupied readings in January, because the January occupants used much dimmer light. To fix this we trained the models on extra copies of the data in which sensors fail at random and the room is dark (notebook 3). A model trained this way cannot depend on one sensor. We then tested it in three ways: a stress test with each sensor type broken, an ablation that removes one sensor type at a time, and Leave-One-Day-Out evaluation.

The final model is Random Forest. KNN had a slightly higher average validation score (0.945 against 0.921), but Random Forest has the best worst case when sensors fail (0.894 against 0.727) and missed no occupied reading in Leave-One-Day-Out.

![Sensor importance and ablation](figures/11_sensor_importance_ablation.png)

## 4. Controller and energy savings

The controller (`src/controller.py`) turns the prediction into ON/OFF decisions:

1. Someone is detected: AC and lights turn ON at once.
2. The model says "empty" for 10 minutes in a row.
3. The lights blink for one minute; any movement cancels the switch-off.
4. AC and lights turn OFF.

If someone adjusts the AC by hand, the room stays ON until the readings show the person has left (no motion and "empty" for 15 minutes).

Notebook 4 replays all seven days with a simulated 1.5 kW AC and 0.2 kW of lights. Prices come from the Saudi Energy tariff that starts on 1 January 2027: 0.25 SAR/kWh for one room and 0.35 SAR/kWh for a large building.

| Strategy | Energy (kWh) | Saving | Minutes off while people were in the room |
|---|---|---|---|
| Always on during open hours | 73.8 | 0% | 0 |
| Motion rule | 33.4 | 55% | 3 |
| Random Forest (final) | 34.2 | 54% | 0 |
| Perfect knowledge | 27.9 | 62% | 0 |

With the motion sensors broken, the motion rule left the January occupants without AC for all 152 occupied minutes, and the Random Forest for none.

![Energy by strategy](figures/12_energy_by_strategy.png)

## 5. Ethics and social implications

- Privacy: no cameras, and the sound sensors record a level only. Decisions are made per room, and the data is used only for energy control, as the Saudi Personal Data Protection Law requires.
- Safety: switching the AC off on people in summer can harm health. The off-delay, the blinking warning, the manual override and a fall-back to manual control protect against this.
- Fairness: people who sit still or in a dim room could be treated as absent. Training with dark rooms and broken sensors keeps them detected in our tests.
- Consent and security: occupants should know what is measured, and devices need encrypted communication because occupancy data shows when a room is empty.
- Society: lower bills and emissions support Saudi Vision 2030. Sensors cost money, so large organisations may benefit first.

## 6. Limitations

The data covers one room, seven days and at most three people, with no AC running, so the energy figures are a simulation. The January test was examined more than once during development; Leave-One-Day-Out gives a second check. A real deployment needs data from Saudi rooms in summer.

## Project structure

```
data/raw/            original dataset
data/processed/      train and test sets, saved predictions
notebooks/           Jupyter notebooks, run in order 01 to 04
src/                 feature and sensor-failure code, room controller
figures/             plots produced by the notebooks
models/              trained models and results (JSON)
```

| Notebook | Content |
|---|---|
| 01_data_exploration_preprocessing | data checks, exploration, target, split by day |
| 02_model_training_comparison | Random Forest, SVM and KNN, baselines, the dim-light problem and its fix |
| 03_sensor_fusion_robustness | training with broken sensors, stress test, ablation, Leave-One-Day-Out, final model |
| 04_energy_savings_smart_control | controller, energy and cost with the official tariff |

## How to run

```
pip install -r requirements.txt
jupyter notebook notebooks/
```

Run the notebooks in order. Notebook 4 uses the model saved by notebook 3.

## References

1. Singh, A. P., and Chaudhari, S. (2018). Room Occupancy Estimation [Dataset]. UCI Machine Learning Repository. https://doi.org/10.24432/C5P605
2. Singh, A. P., Jain, V., Chaudhari, S., Kraemer, F. A., Werner, S., and Garg, V. (2018). Machine learning-based occupancy estimation using multivariate sensor nodes. 2018 IEEE Globecom Workshops.
3. Pedregosa, F., et al. (2011). Scikit-learn: Machine learning in Python. Journal of Machine Learning Research, 12, 2825-2830.
4. Saudi Energy. Consumption tariffs. https://www.se.com.sa/en/Ourservices/ColumnC/Bills-and-Consumption/ConsumptionTariffs
