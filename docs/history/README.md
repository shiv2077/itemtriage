# v1, withdrawn

The first version of this repository was a hallucination detector with a risk index and a chat
frontend. An audit found that its headline AUROCs were contaminated: the benchmark graded the
intervention template instead of the model's answer whenever the risk score was high, and thresholds
and weights were chosen on the reported rows. The numbers were withdrawn and the code removed. The audit
and the v1 documents are in this folder. Commit [`6ebca9bf`](../../../../tree/6ebca9bfad08799486a74527e1a7d8a47fe7f4a7) holds part of the v1 code. Links
in these documents to `backend/`, `frontend/`, `eval/` and other code paths refer to the v1 tree at that commit.
