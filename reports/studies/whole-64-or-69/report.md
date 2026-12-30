# whole-64-or-69: a study

Made 2026-12-30.

## Summary

This study asked which teacher makes the better student from nothing in 30 minutes of copying: whole-64 or the published whole-69. On the same 50 tries of the selection-seen exam, the student of whole-64 passed 20 (40 per cent) and the student of whole-69 passed 5 (10 per cent). The difference of 30 per cent points is beyond chance (chance band 0.162, by chance 0.003), so the expectation that both pass about as many is not met. The student of whole-69 fell in 12 tries and had 7 faults, the student of whole-64 had 0 of each. Each setting ran once, and the teachers' own exam results are not recorded, so the facts cannot say whether whole-64 is the better teacher in general or only the easier one to copy in this time.

## Method

Each student was trained from nothing with copy_whole.py against one teacher's policy.bin, with the same recorded settings, packages and machine; the only recorded difference is which teacher's folder the command names. Both were then put through the same exam (selection-seen, set selection, seeds 1000100..1000150, arena pickup+dropoff, level 0, same exam code 24cae04) for 50 tries each. Because the tries are the same for both, the comparison is paired try by try, which answers the question of which student is better on this exam as far as a single run per teacher can. The method has gaps: the command says --minutes 30 while the recorded setting says minutes 60, and the end time and curves are not recorded, so how long each student actually trained is not known. The code of the training runs is not recorded either, so the empty code difference does not show the code was the same.

### whole-64-or-69

Question: Which teacher makes the better student in 30 minutes from nothing: whole-64 or the published whole-69?

Expected: both students pass about as many tries of the Rust exam

| Run | From | Teacher | Started | Minutes | Rounds | Ended by | Machine | Note |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| student-of-whole-69 (baseline) | - | - | 2026-12-30 04:33:43 | - | - | - | NVIDIA GeForce RTX 4090 | - |
| student-of-whole-64 | - | - | 2026-12-30 04:33:43 | - | - | - | NVIDIA GeForce RTX 4090 | - |

Commands that differ:

|  | student-of-whole-69 | student-of-whole-64 |
| --- | --- | --- |
| `command` | `/root/w/training/src/training/gpu/copy_whole.py ../carry/whole-69/student.toml --robot ../carry/robot.json --teacher ../carry/whole-69/policy.bin --name NAME --minutes 30` | `/root/w/training/src/training/gpu/copy_whole.py ../carry/whole-64/student.toml --robot ../carry/robot.json --teacher ../carry/whole-64/policy.bin --name NAME --minutes 30` |

## Results

Student of whole-64: 20 of 50 passed, share 0.4 (0.276 to 0.538). Student of whole-69: 5 of 50 passed, share 0.1 (0.043 to 0.214). Difference 0.3 against a chance band of 0.162, by chance 0.003: beyond chance. Of the same 50 tries, 19 pass now that did not with the baseline, and 4 no longer pass. Both students take hold almost always (48 and 49 of 50), so the grip is not where they differ. They differ in what follows: the student of whole-64 lifted in 30 tries, the student of whole-69 in 19. The student of whole-69 fell in 12 tries and had 7 faults; the student of whole-64 fell in 0 and had 0 faults. The most frequent failure is shared: 'took hold .. and never lifted it, standing .. away' in 20 tries for the student of whole-64, and in 24 tries standing plus 7 more with a fall for the student of whole-69. After lifting, the student of whole-64 mostly fails by 'let go .. from the mark' (6) and 'lost it on the way' (3); the student of whole-69 by 'lost it on the way' (7, and 4 more with a fall), with 'let go .. from the mark' in 2. The student of whole-69 also placed once but fell, which did not count as passed. What 'faults' and 'dropped' count is not stated in the facts, so they are reported without reading.

### whole-64-or-69

`selection-seen` (the exam that decides):

| Run | Passed | Share | Likely (95 %) | Against baseline | Same tries | Fell |
| --- | --- | --- | --- | --- | --- | --- |
| student-of-whole-69 | 5 of 50 | 10 % | 4-21 % | - | - | 12 |
| student-of-whole-64 | 20 of 50 | 40 % | 28-54 % | +0.300 (chance 0.162) | +19 -4, p 0.003 | 0 |

How the tries of student-of-whole-69 ended: 24 took hold .. and never lifted it, standing .. away, 7 lost it on the way, 7 fell; took hold .. and never lifted it, standing .. away, 5 placed, 4 fell; lost it on the way, 2 let go .. from the mark, 1 fell; placed.

How the tries of student-of-whole-64 ended: 20 took hold .. and never lifted it, standing .. away, 20 placed, 6 let go .. from the mark, 3 lost it on the way, 1 placed it, then moved it away.

Machine time: not recorded.

## To be careful about

- whole-64-or-69, study: every setting ran once: how much two equal runs differ is unknown
- whole-64-or-69, student-of-whole-69: not recorded: ended, curves, study
- whole-64-or-69, student-of-whole-64: not recorded: ended, curves, study

## Conclusion

For whole-64-or-69: on this exam and with one run each, whole-64 made the better student, 40 per cent against 10 per cent, beyond chance. The expectation that both students pass about as many tries is not met. This is an answer about these students, not yet about the teachers: whether a second run with the same teacher would land in the same place is unknown, and so is whether the gap comes from whole-69 being harder to copy, from the training time, or from something unrecorded in the runs.

## Limits

- Every setting ran once: how much equal runs differ is unknown, so the chance band covers only the luck of the exam tries, not the luck of training.
- Not recorded for both runs: ended, curves, study. The training length is unclear, as the command says 30 minutes and the settings say 60.
- The teachers' own results on this exam are not in the facts, and the teacher field of both runs is empty. Whether a student falls short of its teacher, and by how much, is not known.
- The code of the training runs is not recorded, so it is not known that both ran the same code.
- The exam is the selection set with things told by 'seen', arena pickup+dropoff, level 0. Nothing is known about other sets, other arenas, higher levels or a held-out set.
- The question names a Rust exam; the facts record source 'lab' and do not say more about how the exam was run.
- The verdict texts are shortened ('..'), so the distances in them are not known.

## Theories

- New: whole-69 is harder to copy in a short training than whole-64: its student does not get its balance, which shows as falls and faults that the student of whole-64 does not have. Because: studies/whole-64-or-69/runs/student-of-whole-69/exams/selection-seen/fell, studies/whole-64-or-69/runs/student-of-whole-69/exams/selection-seen/faults, studies/whole-64-or-69/runs/student-of-whole-64/exams/selection-seen/fell, studies/whole-64-or-69/compare/student-of-whole-64/selection-seen/difference.
  To try it: Put both teachers through selection-seen on the same seeds and record, during training, how far each student's actions are from its teacher's. If whole-69 passes at least as often as whole-64 but its student stays further from it, the theory holds; if whole-69 itself falls on these tries, the falls come from the teacher.
- New: The gap is a matter of training time and not of the teacher: with more minutes the student of whole-69 catches up. Because: studies/whole-64-or-69/runs/student-of-whole-69/settings/minutes, studies/whole-64-or-69/differ/command/command/student-of-whole-69, studies/whole-64-or-69/cautions.
  To try it: Train both students longer with curves recorded, and examine saved states along the way on the same seeds. If the difference shrinks to within chance, time is the cause.
- New: Taking hold without lifting is a failure of copying in general and not of either teacher: both students stop too far from the object to lift it, whichever teacher they copy. Because: studies/whole-64-or-69/runs/student-of-whole-64/exams/selection-seen/verdicts, studies/whole-64-or-69/runs/student-of-whole-69/exams/selection-seen/verdicts, studies/whole-64-or-69/runs/student-of-whole-64/exams/selection-seen/gripped, studies/whole-64-or-69/runs/student-of-whole-64/exams/selection-seen/lifted.
  To try it: Count this verdict for both teachers on the same seeds. If the teachers rarely show it, train a student with a larger share of starts at the hold (env.starts.gripped, env.starts.grasp) and see whether the count of lifted rises beyond chance.
- New: A student that practises from the states where it itself fails, with the teacher's correction there, loses fewer objects on the way and falls less than a student that mostly sees the teacher's own states. Because: research/kim-2025, research/he-2025.
  To try it: Check in copy_whole.py whose states the student trains on. Run a student of whole-69 that starts practice from states its own earlier tries reached before a fall or a loss, and compare fell and 'lost it on the way' with this baseline on the same seeds.
- New: A teacher trained with a penalty for what its student cannot follow gives a better student than a teacher trained alone, even if the teacher itself scores lower. Because: research/messikommer-2024.
  To try it: Train a next teacher with a penalty on the distance between its actions and those of a student trained alongside, and compare its student with the student of whole-64 on selection-seen.

## From other people's work, not measured here

- [Student-Informed Teacher Training](https://arxiv.org/abs/2412.09149) (Nico Messikommer, Jiaxu Xing, Elie Aljalbout, Davide Scaramuzza, 2024), `messikommer-2024`.
  It says: A teacher trained with privileged knowledge and without regard to its student can learn behaviour the student cannot copy from what it observes. Training both together, with a penalty in the teacher's reward for the difference between teacher and student actions and a step that aligns them, is reported to help on maze navigation, vision-based quadrotor flight and manipulation.
  For us: Treat 'which teacher is better' as 'which teacher can be copied': measure the action difference between each student and its teacher, and consider training the next teacher with a penalty for what the student cannot follow.
- [Distilling Realizable Students from Unrealizable Teachers](https://arxiv.org/abs/2505.09546) (Yujin Kim, Nathaniel Chin, Arnav Vasudev, Sanjiban Choudhury, 2025), `kim-2025`.
  It says: When the student sees less than the teacher, copying leads to states the teacher never visits and the student's policy degrades. The paper proposes a student that asks the teacher for corrections only where needed and restarts from recovery states, and a variant that chooses where training starts; it reports better training efficiency and final performance than standard teacher-student baselines.
  For us: Start the student's practice from states just before its own falls and losses, with the teacher's action as the target there, to address 'lost it on the way' and the falls of the student of whole-69.
- [Humanoid Horizon: Extending Task Horizon in Whole-Body Loco-Manipulation via Parallel Training, Dynamic Starting, and Reward Gating](https://arxiv.org/abs/2610.08320) (Haozhuo Zhang, Qiang Zhang, Jian Tang, Mingzhe Ni, Michele Caprio, Angelo Cangelosi, Wei Pan, 2026), `zhang-2026`.
  It says: In long humanoid carrying tasks, training over-attends to the early, easily rewarded stages, and attention to later stages degrades earlier ones. The paper trains all stages at once under a shared policy, starts later stages from the end states of earlier rollouts, and withholds later reward when an earlier object is displaced. The abstract describes no teacher-student training.
  For us: The students do the early stage (take hold) almost always and fail at the next (lift). The start shares in the settings already spread practice over stages; try drawing those starts from the student's own end states of the stage before, and raising the share at the hold.
- [VIRAL: Visual Sim-to-Real at Scale for Humanoid Loco-Manipulation](https://arxiv.org/abs/2511.15200) (Tairan He, Zi Wang, Haoru Xue, Qingwei Ben, Zhengyi Luo, Wenli Xiao, Ye Yuan, Xingye Da, Fernando Castañeda, Shankar Sastry, Changliu Liu, Guanya Shi, Linxi Fan, Yuke Zhu, 2025), `he-2025`.
  It says: A privileged teacher for a long humanoid carrying task is distilled into a vision-based student with a mix of copying on the student's own rollouts and on the teacher's rollouts. The paper reports that training with little compute often fails and that scale makes both teacher and student training reliable.
  For us: A short training on a single GPU may be the unreliable regime: repeat each run to see the spread before trusting the ranking, and try mixing teacher-led and student-led rollouts during copying.

## Next

- Repeat both runs with other training seeds, with ended and curves recorded, to learn how much equal runs differ and whether the difference of 0.3 holds.
- Put both teachers through selection-seen on the same seeds, so each student can be compared with its own teacher and the falls and the 'never lifted' verdict can be placed with teacher or student.
- Settle the training length: the command says 30 minutes and the settings say 60. Record which one applied, and the code of the training runs.
- Train both students longer and examine them along the way, to separate 'harder to copy' from 'needs more time'.
- Work on the shared failure, taking hold without lifting: try a larger share of starts at the hold and starts drawn from the student's own states.
- Confirm the ranking on a set other than selection before choosing a teacher on it.
