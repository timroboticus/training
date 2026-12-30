# whole-64-or-69: a study

Made 2026-12-30.

## Summary

This study asked which teacher makes the better student when a student is trained from nothing for 30 minutes: whole-64 or the published whole-69. The expectation was that both students would pass about as many tries. They did not: the student of whole-64 passed 20 of 50 tries (40 per cent) and the student of whole-69 passed 5 of 50 (10 per cent), a difference beyond the chance of the exam. The student of whole-69 also fell in 12 tries and had 7 faults, where the student of whole-64 had none of either. Each student was trained once, so how much two equal runs differ is not known, and the result is a strong hint that whole-64 is the better teacher to copy, not yet a settled finding.

## Method

Two students with the same network (same inputs, outputs and parameter count) were trained by the same copying program on the same machine and packages, started at the same time. The only recorded difference is the command: which teacher's policy and which student.toml were used. Both students then took the same exam, selection-seen, on the same 50 seeds at level 0 with the same code, so the tries can be compared one for one. This answers the question in so far as the teacher is the only thing that differs. Three things weaken that: each arm ran once; the two student.toml files come from different folders (their listed settings are the same, but only the listed settings were compared); and the settings record minutes as 60 while the command says 30, so the true training length is not certain. The end time and the training curves were not recorded, and the teachers' own exam results are not in the facts.

### whole-64-or-69

Question: Which teacher makes the better student in 30 minutes from nothing: whole-64 or the published whole-69?

Expected: both students pass about as many tries of the Rust exam

| Run | Against | From | Teacher | Started | Minutes | Rounds | Ended by | Machine | Note |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| student-of-whole-69 | is a baseline | - | - | 2026-12-30 04:33:43 | - | - | - | NVIDIA GeForce RTX 4090 | - |
| student-of-whole-64 | student-of-whole-69 | - | - | 2026-12-30 04:33:43 | - | - | - | NVIDIA GeForce RTX 4090 | - |

What differs from the baseline:

| Run | What | Baseline | Run |
| --- | --- | --- | --- |
| student-of-whole-64 | `command` | `/root/w/training/src/training/gpu/copy_whole.py ../carry/whole-69/student.toml --robot ../carry/robot.json --teacher ../carry/whole-69/policy.bin --name NAME --minutes 30` | `/root/w/training/src/training/gpu/copy_whole.py ../carry/whole-64/student.toml --robot ../carry/robot.json --teacher ../carry/whole-64/policy.bin --name NAME --minutes 30` |

## Results

Student of whole-64: 20 of 50 passed, 40 per cent (range 0.276 to 0.538). Student of whole-69: 5 of 50 passed, 10 per cent (range 0.043 to 0.214). The difference is 0.3 against a chance band of 0.1625, and the odds of this by chance are 0.003; on the same 50 tries, 19 now pass that did not and 4 no longer pass. Both students took hold almost every time (48 and 49 of 50), so the gap opens after the grip. The student of whole-64 lifted in 30 tries, the student of whole-69 in 19. The student of whole-69 dropped the object in 19 tries, fell in 12 and had 7 faults; the student of whole-64 dropped it in 14 and had 0 falls and 0 faults. The most common failure in both is 'took hold .. and never lifted it, standing .. away': 20 tries for the student of whole-64, and 24 plus 7 more with a fall for the student of whole-69. 'Lost it on the way' came 3 times for the student of whole-64 and 7 times plus 4 with a fall for the student of whole-69. 'Let go .. from the mark' came 6 times against 2, and the student of whole-64 once placed the object and then moved it away.

### whole-64-or-69

`selection-seen` (the exam that decides):

| Run | Result | Tries | Likely (95 %) | Against baseline | Chance reaches | Same tries: better, worse | Fell |
| --- | --- | --- | --- | --- | --- | --- | --- |
| student-of-whole-69 | 5 of 50, 10 % | 50 | 4-21 % | - | - | - | 12 |
| student-of-whole-64 | 20 of 50, 40 % | 50 | 28-54 % | +0.3 | 0.1625 | +19 -4, p 0.003 | 0 |

Of 1 runs held against a baseline: 1 better, 0 worse, 0 within chance or unknown; +0.3 on average. The runs of 1 of 1 baselines are better on average.

How the tries of student-of-whole-69 ended: 24 took hold .. and never lifted it, standing .. away, 7 lost it on the way, 7 fell; took hold .. and never lifted it, standing .. away, 5 placed, 4 fell; lost it on the way, 2 let go .. from the mark, 1 fell; placed.

How the tries of student-of-whole-64 ended: 20 took hold .. and never lifted it, standing .. away, 20 placed, 6 let go .. from the mark, 3 lost it on the way, 1 placed it, then moved it away.

Machine time: not recorded.

## To be careful about

- whole-64-or-69, study: ran once, so how much two equal runs differ is unknown: student-of-whole-64
- whole-64-or-69, student-of-whole-69: not recorded: ended, curves, study
- whole-64-or-69, student-of-whole-64: not recorded: ended, curves, study

## Conclusion

On this one pair of runs, whole-64 made the better student, and the expectation that both would pass about as many tries did not hold: the difference is beyond the chance of the exam. Because each student was trained once, it is not known how much of the difference comes from the teacher and how much from one training run differing from another. So the answer is: whole-64 looks better as a teacher for a 30-minute student, not yet confirmed by a repeat.

## Limits

- Each student was trained once, so how much two equal runs differ is unknown; the chance band covers only the exam's 50 tries, not the training.
- One exam only: selection-seen, level 0, arena pickup+dropoff, where things are told by 'seen'. Nothing is known about other levels, arenas or exam sets.
- The teachers' own results on this exam are not in the facts, so it is not known whether whole-64 is itself better than whole-69 or only easier to copy.
- The end time and the training curves were not recorded, so it is not known how long each student really trained or whether either was still improving when it stopped.
- The settings record minutes as 60 while the command says 30; which one applied is not known from the facts.
- The two students used student.toml files from different folders. The listed settings are the same, but anything not listed is not known to be the same.
- The conclusion is about a student trained from nothing for a short time. It says nothing about longer training or about which teacher is better used directly.

## Theories

- New: The gap between the two students is real and caused by the teacher, not by one training run differing from another. Because: studies/whole-64-or-69/compare/student-of-whole-64/selection-seen/difference, studies/whole-64-or-69/compare/student-of-whole-64/selection-seen/by_chance, studies/whole-64-or-69/cautions.
  To try it: Train each student again several times with different training seeds and examine all on the same 50 seeds. If every student of whole-64 beats every student of whole-69 beyond chance, the theory holds; if the repeats overlap, it does not.
- New: whole-69 is harder to copy than whole-64 in a short time: it may act on things the student cannot pick up quickly, so its student ends up unsteady. The falls and faults appear only in the student of whole-69. Because: studies/whole-64-or-69/runs/student-of-whole-69/exams/selection-seen/fell, studies/whole-64-or-69/runs/student-of-whole-69/exams/selection-seen/faults, studies/whole-64-or-69/runs/student-of-whole-64/exams/selection-seen/fell, research/messikommer-2024, research/kim-2025.
  To try it: Examine both teachers themselves on selection-seen with the same 50 seeds, and record for each student how far its actions are from its teacher's during training. If whole-69 passes as often as whole-64 or more, yet its student stays further from it, whole-69 is the harder one to copy.
- New: The student of whole-69 mainly lacks time, not a good teacher: with longer training its falls would go and it would catch up. Because: studies/whole-64-or-69/runs/student-of-whole-69/exams/selection-seen/fell, studies/whole-64-or-69/runs/student-of-whole-69/missing, research/he-2025.
  To try it: Train both students for longer with the curves recorded, and examine at several points in time. If the gap closes as training goes on, time was the cause; if it stays, the teacher is.
- New: The step from grip to lift is the shared weak point of copying, whichever the teacher: both students take hold almost always, yet the most common verdict for both is that they took hold and never lifted, standing away. Because: studies/whole-64-or-69/runs/student-of-whole-64/exams/selection-seen/gripped, studies/whole-64-or-69/runs/student-of-whole-64/exams/selection-seen/lifted, studies/whole-64-or-69/runs/student-of-whole-69/exams/selection-seen/gripped, studies/whole-64-or-69/runs/student-of-whole-69/exams/selection-seen/lifted, studies/whole-64-or-69/runs/student-of-whole-64/exams/selection-seen/verdicts, studies/whole-64-or-69/runs/student-of-whole-69/exams/selection-seen/verdicts.
  To try it: Train a student of whole-64 with a larger share of starts at the gripped stage (env.starts.gripped) and nothing else changed, and compare the count of 'took hold .. and never lifted it' on the same 50 seeds. Also check how far the robot stands from the object in those tries against the teacher in the same tries.
- New: Adding the task's own reward to the copying, instead of copying alone, would let a student get past what it cannot copy from its teacher, such as the lift. Because: research/weihs-2020.
  To try it: Train a student of whole-64 with a loss that mixes copying and the reward, weighted towards the reward where the student and teacher disagree, and compare with the plain student on the same 50 seeds.

## From other people's work, not measured here

- [Student-Informed Teacher Training](https://arxiv.org/abs/2412.09149) (Nico Messikommer, Jiaxu Xing, Elie Aljalbout, Davide Scaramuzza, 2024), `messikommer-2024`.
  It says: A student that sees less than its teacher may be unable to copy it, because the teacher was trained without regard to what the student can copy. Training the teacher with a penalty on the gap between teacher and student actions, plus a step that aligns the two, gives a teacher the student can follow. Shown on vision-based quadrotor flight and manipulation.
  For us: Measure the gap between teacher and student actions for whole-64 and whole-69 to see which is easier to copy. If whole-69 is the harder one, train the next teacher with a penalty on that gap.
- [Bridging the Imitation Gap by Adaptive Insubordination](https://arxiv.org/abs/2007.12173) (Luca Weihs, Unnat Jain, Iou-Jen Liu, Jordi Salvador, Svetlana Lazebnik, Aniruddha Kembhavi, Alexander Schwing, 2020), `weihs-2020`.
  It says: When the teacher uses information the student lacks, pure copying gives a weaker student, the 'imitation gap'. Weighting the copying loss against the reward loss on the fly during training did better than pure copying, pure reinforcement learning, and fixed mixes of the two.
  For us: Mix the task reward into the student's training and lean on it where the student cannot match the teacher, to attack the tries where the student takes hold but never lifts.
- [Distilling Realizable Students from Unrealizable Teachers](https://arxiv.org/abs/2505.09546) (Yujin Kim, Nathaniel Chin, Arnav Vasudev, Sanjiban Choudhury, 2025), `kim-2025`.
  It says: A student that sees less than its teacher drifts into states where the teacher's advice cannot be followed, and the policy gets worse. Asking the teacher only when needed, and restarting the student from states it can recover from, improved training speed and final performance on simulated and real robot tasks.
  For us: Start more of the student's training episodes from states just before its failures (gripped but not lifted, carrying and unsteady) instead of only the fixed mix of starts, and see whether falls and drops go down.
- [VIRAL: Visual Sim-to-Real at Scale for Humanoid Loco-Manipulation](https://arxiv.org/abs/2511.15200) (Tairan He, Zi Wang, Haoru Xue, Qingwei Ben, Zhengyi Luo, Wenli Xiao, Ye Yuan, Xingye Da, Fernando Castañeda, Shankar Sastry, Changliu Liu, Guanya Shi, Linxi Fan, Yuke Zhu, 2025), `he-2025`.
  It says: A full-state teacher for humanoid pick-and-place was copied into a vision student with a mix of online correction and plain copying. The amount of compute was critical: training with little compute often failed, and scaling it up made teacher and student training reliable.
  For us: A short run on one GPU may simply be too little for the harder teacher. Repeat the comparison with longer training before concluding that whole-69 is the worse teacher in general.

## Next

- Repeat both students several times with different training seeds and examine on the same 50 seeds, so that the difference between equal runs is known and the teacher effect can be confirmed or not.
- Record what is missing in the next runs: the end time, the training curves and the study name, and settle whether training ran 30 or 60 minutes.
- Examine the two teachers themselves on selection-seen with the same 50 seeds, to tell a better teacher apart from one that is only easier to copy.
- Compare the two student.toml files in full, to be sure the teacher is the only difference.
- Look at the 12 tries in which the student of whole-69 fell and its 7 faults: when in the try they happen and what the teacher does in the same tries.
- Train both students for longer with curves recorded, to see whether the gap closes with time.
- Work on the shared failure 'took hold .. and never lifted it, standing .. away': try more starts at the gripped stage, and a student loss that mixes in the task reward.
