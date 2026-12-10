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

And add:

> The engagement switch G_toggle can be set in two ways: by a wave near the face, or by calling the assistant by name ("Hey Nova"). The name is spotted in a streaming recogniser while the user is still speaking, so the system is switched on before the rest of the sentence ("…inspect fan blade seven") is fused. Only the name among the first three words counts as a call; later in a sentence it is a mention.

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

> An ablation of the gesture recognisers with no pretraining, HaGRIDv2 pretraining, HaGRIDv2 + Jester pretraining, Jester data mixed into training at three different amounts, and training with and without live-length windows, all measured on participants not seen in training.

## 17. Section 6, add to "Gesture recogniser": train and score it the way it runs

> The recordings last 1.2 to 2.0 s, but at run time the recogniser classifies a sliding 1.0 s window and fires only after three consecutive confident frames. A model trained only on whole recordings scored 98% on whole held-back recordings of one participant but recognised only 69% of the same gestures when they were replayed frame by frame through the run-time logic; swipes, whose movement fills a short part of the recording, were missed entirely. We therefore also train on 1.0 s windows cut from each recording (every 0.15 s; for moving gestures only windows that contain at least 60% of the recording's movement, for held poses and non-gestures all windows), which raised the replayed recognition to 89-100% in the same check. Every model is scored the same way: each held-out recording, with 0.6 s of the resting hand added before and after, is fed frame by frame through the exact run-time recogniser, and we report the share of gestures recognised correctly, recognised as a different gesture (the dangerous error), and missed, and the share of non-gesture recordings on which anything fired. The model and training recipe used in the demo are chosen automatically by this replayed score (recognition minus twice the wrong and false recognitions), not by whole-clip accuracy.

## 18. Section 6, new paragraph: a one-minute setup for new users

> Judges and other first-time users cannot record fifteen examples of every gesture. The base recogniser is trained on other people and is evaluated only on people it has never seen, so it works without any setup. When the face recogniser sees a face it does not know for three seconds, the interface offers an optional one-minute setup: Face ID enrolment and two examples of each gesture with the user's usual hand, presented as a short tutorial with instant feedback from the live recogniser. The examples become personal prototypes: the average embedding of the user's examples for each gesture, against which each new movement is compared and blended with the network's output; no retraining is needed. Because prototypes belong to the embedding space of one specific model, they are rebuilt automatically whenever the model is retrained. The benefit is measured with the same held-out people: the first two recordings of each gesture act as the setup and the remaining recordings are scored, with and without the prototypes.

## 19. Section 6, add to "Speech understanding": a fast path, and how it was chosen

> Running the language model on every utterance took 1.2 to 2.5 s from the end of speech, above our 1.5 s target. Most commands are short and plain ("inspect blade seven", "mark this"), and for those the keyword parser already has the whole answer. The language model is therefore skipped when the utterance has at most eight words, was heard with confidence of at least 0.6, contains exactly one command word, names exactly one part (or says "this" while the user points), and contains no negation, correction or question word; everything else goes to the language model. We compared the options on a fixed set of 102 utterances covering plain commands, free phrasing, corrections ("don't remove it, inspect it"), questions, chatter, misheard words and pointing, counting both accuracy and "dangerous" answers (a command executed that the user did not ask for). Keywords alone were right 74.5% of the time with 7.8% dangerous answers; the language model on every utterance was right 97.1% with 1.0% dangerous but a median of 1.3 s; the combination kept 97.1% and 1.0% while answering half of the utterances in a few milliseconds (median 6 ms, 90th percentile 1.8 s). Two other local models of similar size were clearly worse (86-88% right, about 10% dangerous). The remaining errors showed two gaps, plural part names ("the exhausts") and questions that contain a command word ("what should I do next"), which are now handled before the language model is asked; on the same set the combination then scored 99.0% with no dangerous answers (median 4 ms). The one remaining miss, "what about this one", is ambiguous even to a person. This set was written by us and is small, so these figures show the relative merit of the options rather than accuracy on unseen speakers.

## 20. Section 6, add to "Operator verification": a face gallery that follows the user

> Faces change over weeks (beard, haircut, glasses), and a gallery frozen at enrolment slowly stops matching. While the signed-in user is recognised with a high score (at least 0.55, leading every other enrolled user by 0.10), still resembles their own enrolment samples (at least 0.40), the image is of good quality and the liveness check has been passed, the system may add one new sample per minute to a small adaptive set (at most ten, oldest replaced). The enrolment samples themselves never change, so the gallery cannot drift to a different person, and a face that is close to two enrolled users is never added. In a simulation where the appearance drifted steadily, a frozen gallery lost the user while the adaptive gallery kept recognising them, and impostors were still rejected.

## 21. Section 6, "Evaluation" paragraph: how the baselines are computed

> Every decision logs, for each input, its reliability and its probabilities over commands and parts, together with the positions of the targets. The baselines are therefore computed on exactly the same trials by re-deciding each logged trial offline: (a) the usual fixed rule, in which the spoken command wins and the part is the one named, else the one pointed at, else the one looked at; (b) the same equation with fixed weights that ignore each input's reliability; (c) the equation without the cross-input conflict rule; (d) the equation without the crowding term (λ = 0). As a check that the logs are complete enough, the proposed system is also re-decided offline and compared with what it did live. False activations are measured while a participant carries on ordinary activities (talking with their hands, reaching, typing) with the system switched on, and each logged decision is re-decided with no intent gate, the rule-based gate and the learned gate.

## 22. Section 6, new paragraph: an assistant that converses and speaks up

> Beyond commands, the user can talk to the assistant freely. Questions, and other speech when the assistant is addressed by name or the user faces the screen with the system switched on, are answered by the same local language model, streamed sentence by sentence so speech output can start after about half a second. To keep answers about the job truthful, the prompt carries the live facts (work order, every procedure step with its specification and warnings, part numbers of the relevant parts, sensor readings, recent actions) and the model is told to answer from them only and to say when it does not know; in a check it declined to give an oil pressure or a part number it had not been given, instead of inventing one. The conversation cannot trigger actions: those still go through the fusion engine and its confirmation rules. The assistant also speaks up on its own, using fixed rules and fixed wording so that a proactive message can never contain an invented number: a greeting with what is still open, an alert when a sensor exceeds its limit, the safety warning before a risky step, an offer to start the next fault when one is finished, an offer to inspect a faulty part the user keeps looking or pointing at, and the next step after a long pause. An offer is answered with "yes" or a thumbs-up and then runs as a normal command. Proactive messages are rate-limited, suppressed while the user is busy or talking, and can be silenced by voice ("be quiet"), except safety alerts.

## 16. New references (add)

[22] J. Materzynska, G. Berger, I. Bax, and R. Memisevic, "The Jester Dataset: A Large-Scale Video Dataset of Human Gestures," in *Proc. IEEE/CVF Int. Conf. Computer Vision Workshops (ICCVW)*, 2019, pp. 2874–2882.

[23] A. Radford, J. W. Kim, T. Xu, G. Brockman, C. McLeavey, and I. Sutskever, "Robust Speech Recognition via Large-Scale Weak Supervision," in *Proc. Int. Conf. Machine Learning (ICML)*, PMLR vol. 202, 2023, pp. 28492–28518.

[24] K. Pfeuffer, M. Vidal, J. Turner, A. Bulling, and H. Gellersen, "Pursuit Calibration: Making Gaze Calibration Less Tedious and More Flexible," in *Proc. ACM Symp. User Interface Software and Technology (UIST)*, 2013, pp. 261–270.

[25] J. Deng, J. Guo, N. Xue, and S. Zafeiriou, "ArcFace: Additive Angular Margin Loss for Deep Face Recognition," in *Proc. IEEE/CVF Conf. Computer Vision and Pattern Recognition (CVPR)*, 2019, pp. 4690–4699.

Note: [23] (ICML) and [24] (ACM UIST) are not IEEE. Check page numbers on the publishers' sites before submitting. Licences to state (confirm each on its model card or dataset page): Jester (research use, Qualcomm/20BN terms), HaGRID (CC BY-SA 4.0 variant), InsightFace ArcFace weights (non-commercial research only), Whisper (MIT), Qwen3.5 (check the Ollama/Hugging Face model card).
