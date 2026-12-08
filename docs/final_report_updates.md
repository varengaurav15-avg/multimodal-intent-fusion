# Final report: changes from the Phase 1 synopsis

Paste-ready text for the final report. Section numbers follow the synopsis.

---

## 1. Objective 3 (wording change)

**Synopsis:** "To evaluate both stages against rule-based methods on participants who were not used in training…"

**Final report:**
> To evaluate both stages against rule-based **and fixed-weight fusion** methods on participants who were not used in training, in terms of false activations per minute, wrong-target rate, command success rate and end-to-end latency.

---

## 2. Section 6, "Perception" paragraph (replace)

> **Perception.** Each webcam frame goes through the MediaPipe Hand Landmarker, which gives 21 landmarks for each of up to two hands, and the MediaPipe Face Landmarker, from which we estimate the head direction (yaw and pitch) from its facial transformation matrix. Both are used through the MediaPipe Tasks API (MediaPipe 1.3). Head direction is calibrated for each user with smooth pursuit [24]: the user follows a dot that moves around the screen for 14 seconds, and a quadratic map from head angles to screen position is fitted, including the user's reaction lag and with outliers (blinks, glances away) removed. Five fixed dots then measure the remaining error. The spread of that error sets how uncertain the gaze estimate is, so a less steady user's gaze counts as weaker evidence. The direction of the index finger gives a pointing ray. Speech is transcribed by Whisper [23] running locally on the GPU, which gives every word with its timestamp, so the pointing direction can be read at the moment the user says a word such as "this" or "there". A small local language model then turns the transcript into a command and a part, constrained so that it can only return commands and parts that exist (Section 6, "Speech understanding"). The offline recogniser Vosk with a restricted grammar runs in parallel as a fallback and as the baseline.

## 3. Section 6, new paragraph after "Perception": gesture recogniser

> **Gesture recogniser.** Each candidate gesture is a 1-second window of landmarks, resampled to 32 frames. For every joint we use its position relative to the wrist in the same frame (hand shape), its position relative to the wrist in the first frame (motion), both divided by the hand size, and a flag for the left or right hand. Both hands are supported; left-hand clips are recorded rather than created by mirroring, because mirroring would reverse direction-dependent gestures such as the leftward swipe. Four small temporal networks are trained on this input and compared: a 1D-CNN with dilated temporal convolutions, a bidirectional GRU with attention pooling, a small Transformer encoder [15], and a spatio-temporal graph convolutional network on the hand skeleton [19]. All four have fewer than 200,000 parameters and run in under 2 ms per decision on a laptop CPU through ONNX Runtime. Because our own data comes from only a few participants, the networks are first pretrained on the hand landmarks provided with HaGRIDv2 [21], which covers tens of thousands of different people, and then fine-tuned on our recordings. Only the annotation files of HaGRIDv2 are used, not its images.

## 4. Section 6, add to "Stage 1: intent gating"

> A gesture is passed to the intent gate only if its calibrated confidence exceeds a threshold τ and the same class is predicted over several consecutive frames. The network's confidences are calibrated with temperature scaling, and τ is chosen on validation participants as the lowest value that keeps false activations on non-command recordings at or below 1%. After a gesture fires, the same hand must return to the non-command class before it can fire again.

## 5. Section 6, "Evaluation" paragraph: add the new baseline

Replace "…and Stage 2 with a fixed speech-over-gesture rule [5], [11]." with:

> …and Stage 2 with a fixed speech-over-gesture rule [5], [11] and with fixed-weight probabilistic fusion, in which the modality weights are learned once and then frozen, as in [20].

And add after "The learned parts will always be tested on people who were not in the training data [7].":

> This is done with leave-one-person-out cross-validation: each participant is tested in turn by a model trained on all the others, and one of the training participants is held out to choose the stopping epoch, the calibration temperature and the confidence threshold.

## 6. Section 7, Expected Outcomes (one line to add)

> A comparison of four temporal recognisers (1D-CNN, GRU, Transformer encoder and ST-GCN), with and without pretraining on HaGRIDv2, on accuracy, false activations and CPU latency.

## 7. Demo application (new subsection, end of Section 6)

> **Demonstration.** Besides the test canvas used for all measurements, where object spacing and noise level are set by the experimenter, the same two-stage system drives a 3D jet-engine maintenance scene modelled on industrial augmented-reality training. The user finds and fixes faults on closely spaced engine parts by voice, gesture and head direction. A live panel shows the scoring equation being evaluated for every command, and a picture-in-picture view shows the hand and face tracking. The demonstration is not used for evaluation.

---

## 8. New references

[20] X. Zhao, H. Li, T. Miao, X. Zhu, Z. Wei, and A. Song, "Learning Multimodal Confidence for Intention Recognition in Human-Robot Interaction," *IEEE Robotics and Automation Letters*, vol. 9, no. 9, pp. 7819–7826, Sept. 2024, doi: 10.1109/LRA.2024.3432352.

[21] A. Nuzhdin, A. Nagaev, A. Sautin, A. Kapitanov, and K. Kvanchiani, "HaGRIDv2: 1M Images for Static and Dynamic Hand Gesture Recognition," arXiv:2412.01508, 2024.

Note: [21] is an arXiv preprint, not IEEE. If the guide requires IEEE-only references, cite the original HaGRID paper instead: A. Kapitanov, K. Kvanchiani, A. Nagaev, R. Kraynov, and A. Makhliarchuk, "HaGRID – HAnd Gesture Recognition Image Dataset," in *Proc. IEEE/CVF Winter Conf. Applications of Computer Vision (WACV)*, 2024. Check the exact page numbers on IEEE Xplore before submitting.

---

## 9. Terms to update everywhere

| Synopsis | Final report |
|---|---|
| MediaPipe Hands | MediaPipe Hand Landmarker |
| MediaPipe Face Mesh | MediaPipe Face Landmarker |
| (hand not stated) | both hands |

---

## 10. Section 6, new paragraph: speech understanding

> **Speech understanding.** Users should not have to learn a fixed set of words. The transcript therefore goes to a 4-billion-parameter language model running locally (Qwen3.5 through Ollama), which is asked for a JSON answer whose schema only allows the commands and part names that exist in the current scene, so it cannot invent a part. It returns the intent (command, question, confirmation, cancellation or choice), the command, and either the named parts with probabilities or a flag that the part was pointed at ("this", "that"). A keyword parser runs on the same transcript; when the two agree the confidence is raised, and when the language model is slow or unavailable the keyword result is used. In the scoring equation the speech evidence is factored as P_v(i) = P_v(command) × P_v(part | command), so speech can name a command without naming a part, and the reliability of speech (its weight) falls with the measured signal-to-noise ratio and the recogniser's own confidence.

## 11. Section 6, add to "Stage 2: scoring"

> Each input gives a probability over the command and over the part separately. When an input has no opinion on one of them (for example "mark this" names no part, and head direction never names a command), it takes the weighted average of the inputs that do, instead of a uniform guess, so that silence never counts as disagreement. Two further rules sit next to the margin check. First, when speech and pointing each clearly favour a different part (each with probability at least 0.7), the system asks which one was meant even if the weighted score has a clear winner, because in maintenance work silently picking one side of a contradiction is worse than asking. Head direction is excluded from this check, since people often look at something other than what they are talking about. Second, when the top two candidates are close but together clearly above the minimum score, the system asks rather than ignoring the command. Commands that cannot be undone ask for a spoken or thumbs-up confirmation, and commands that sign off work also require the verified technician (Section 6, "Operator verification").

## 12. Section 6, new paragraph: learned weights (if trial data allows)

> The modality weights w_k start from fixed values (speech 0.5, gesture 0.3, gaze 0.2) multiplied by each input's current reliability. A small weight network, trained on the conflict-trial logs, can replace them: the weights are a softmax over the inputs present, computed from each input's presence, reliability and how peaked its probabilities are. It is initialised to reproduce the fixed weights exactly, and it is only used if it is more accurate on participants held out from its training; otherwise the fixed weights are kept and that result is reported.

## 13. Section 6, add to "Gesture recogniser": pretraining in two stages

Replace the last two sentences of Section 3 above with:

> Because our own data comes from only a few participants, the networks are pretrained in two stages before being fine-tuned on our recordings: first on the hand landmarks provided with HaGRIDv2 [21], tens of thousands of different people holding static hand shapes, and then on landmarks we extract with MediaPipe from the Jester dataset [22], about 1,300 people performing dynamic gestures such as swipes. Only Jester classes that match ours are used as positives (swiping left and down), and classes that resemble our other gestures (turning the hand, shaking the hand, two-finger gestures) are left out rather than used as negatives. Because the camera orientation of Jester is not documented, it was measured: the wrist of "Swiping Left" clips moves towards the right of the image (median +0.22 of the image width), the opposite of our mirrored view, so every Jester clip is flipped horizontally. The effect of each stage is reported as an ablation under leave-one-person-out cross-validation, with the extra data added only to the training side of each fold.

## 14. Section 6, new paragraph: operator verification

> **Operator verification.** In a factory, signing off a repair must be done by a qualified person. The system recognises who is in front of the camera with an ArcFace face embedding [25] compared with embeddings enrolled for each user. Enrolment collects four good-quality samples at each of five head poses, like a phone's face unlock. Recognition accepts a user only if their score is at least 0.45 and beats the next enrolled user by 0.05; anyone else is a guest, who can use every command except signing off and resetting. Because an ordinary webcam has no depth sensor, a photograph would pass the face match, so a liveness check asks the user to blink and to turn their head in random order, using MediaPipe's eye-blink blendshapes and the head pose. This raises the bar against a printed photo but not against a replayed video; we state this limit. Face data stays on the laptop.

## 15. Section 7, Expected Outcomes (add)

> An ablation of the gesture recognisers with no pretraining, HaGRIDv2 pretraining, HaGRIDv2 + Jester pretraining, and Jester data mixed into training, all measured on participants not seen in training.

## 16. New references (add)

[22] J. Materzynska, G. Berger, I. Bax, and R. Memisevic, "The Jester Dataset: A Large-Scale Video Dataset of Human Gestures," in *Proc. IEEE/CVF Int. Conf. Computer Vision Workshops (ICCVW)*, 2019, pp. 2874–2882.

[23] A. Radford, J. W. Kim, T. Xu, G. Brockman, C. McLeavey, and I. Sutskever, "Robust Speech Recognition via Large-Scale Weak Supervision," in *Proc. Int. Conf. Machine Learning (ICML)*, PMLR vol. 202, 2023, pp. 28492–28518.

[24] K. Pfeuffer, M. Vidal, J. Turner, A. Bulling, and H. Gellersen, "Pursuit Calibration: Making Gaze Calibration Less Tedious and More Flexible," in *Proc. ACM Symp. User Interface Software and Technology (UIST)*, 2013, pp. 261–270.

[25] J. Deng, J. Guo, N. Xue, and S. Zafeiriou, "ArcFace: Additive Angular Margin Loss for Deep Face Recognition," in *Proc. IEEE/CVF Conf. Computer Vision and Pattern Recognition (CVPR)*, 2019, pp. 4690–4699.

Note: [23] (ICML) and [24] (ACM UIST) are not IEEE. Check page numbers on the publishers' sites before submitting. Licences to state (confirm each on its model card or dataset page): Jester (research use, Qualcomm/20BN terms), HaGRID (CC BY-SA 4.0 variant), InsightFace ArcFace weights (non-commercial research only), Whisper (MIT), Qwen3.5 (check the Ollama/Hugging Face model card).
