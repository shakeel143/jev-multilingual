# Evaluation audit
The Hub lists 321,908,998 parameters in the published weights. The adaptation notebook uses a 34/9 split, batch size 8 and three epochs with AdamW, encoder LR 0.000025 and head LR 0.0001. Freezing depends on encoder attribute checks. Verify actual trainable parameter names before claiming only two layers were updated. The public rl_agent_config.json and training_metrics.json describe the larger Urdu run. Store separate multilingual run metadata.

Saved epoch output shows training accuracy 88.24%, 94.12%, 100% and validation 8/9 each epoch. The 9 validation texts have zero exact matches among 34 training texts. No independent checkpoint scoring was performed.

## Roman Sindhi sentiment · saved predictions
| Class | Before | After |
|---|---:|---:|
| Negative | 2/4 | 3/4 |
| Positive | 2/4 | 1/4 |
| Neutral | 4/4 | 4/4 |
| Total | 8/12 | 8/12 |

The gain on neg_03 was offset by the loss on pos_04. Four neutral examples, two negative and one positive appear in the public training split. The five remaining examples moved from 1/5 to 2/5. This retrospective subset was used during development and is too small for claims of generalization.

## Other probes
Both hot/cold contradiction directions passed. The large/small example failed at a reported 0.9997 score. All three inputs appear in training. Urdu sentiment controls passed 3/3, with two inputs in training. These examples check behavior on known texts. They cannot establish broad Urdu retention or calibrated confidence.

The overlap analysis compares exact message text with the [published split files](https://huggingface.co/shakeel143/jev-multilingual/tree/1dd32a45462e7e7db5b87abaf579f4ed767d05a3/data). It does not detect paraphrases. The next evaluation should use fresh independently labeled messages and keep related versions of each message in the same split.
