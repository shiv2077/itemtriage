# v1, withdrawn

The first version of this repository was a hallucination detector with a risk index and a chat
frontend. An audit found that its headline AUROCs were contaminated: the benchmark graded the
intervention template instead of the model's answer whenever the risk score was high, and thresholds
and weights were chosen on the reported rows. The numbers were withdrawn and the code removed. The audit
and the v1 documents are in this folder. The code is at commit [`beab3101`](../../../../tree/beab3101f9363c93367578edd039d18998ff21be).
