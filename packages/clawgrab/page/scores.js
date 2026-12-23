// The published scores of the eight ClawGrab v6 policies, in percent of the 500 test layouts.
// seeds: training seeds 0 to 4. mean: interquartile mean over the seeds, with its 95% interval.
// The same numbers are on each model's card. tests/test_page.py checks the means against the seeds.
const EXPERT = {"reference": 70.4, "random": 80.8};
const SCORES = [
  {"model": "picovla-d-clawgrab-v6-grpo-g4", "name": "PicoVLA-D, GRPO, groups of 4", "how": "400,000 practice steps",
   "reference": {"seeds": [77.6, 82.4, 81.0, 75.8, 80.2], "mean": 79.6, "low": 76.4, "high": 81.9},
   "random": {"seeds": [9.2, 7.0, 5.6, 8.8, 8.8], "mean": 8.2, "low": 6.1, "high": 9.1}},
  {"model": "picovla-d-clawgrab-v6-ppo", "name": "PicoVLA-D, PPO", "how": "819,200 practice steps",
   "reference": {"seeds": [78.2, 74.6, 80.8, 76.0, 71.2], "mean": 76.3, "low": 72.3, "high": 79.9},
   "random": {"seeds": [14.2, 10.4, 9.4, 14.0, 9.6], "mean": 11.3, "low": 9.5, "high": 14.1}},
  {"model": "picovla-d-clawgrab-v6-ppo-400k", "name": "PicoVLA-D, PPO, shorter", "how": "400,000 practice steps",
   "reference": {"seeds": [78.8, 79.6, 73.8, 74.8, 70.6], "mean": 75.8, "low": 71.7, "high": 79.3},
   "random": {"seeds": [8.4, 10.0, 5.6, 11.6, 10.0], "mean": 9.5, "low": 6.5, "high": 11.1}},
  {"model": "picovla-d-clawgrab-v6-grpo-g16", "name": "PicoVLA-D, GRPO, groups of 16", "how": "400,000 practice steps",
   "reference": {"seeds": [46.2, 75.8, 70.8, 69.0, 76.2], "mean": 71.9, "low": 53.8, "high": 76.1},
   "random": {"seeds": [1.4, 4.0, 5.4, 7.2, 14.2], "mean": 5.5, "low": 2.3, "high": 11.9}},
  {"model": "picovla-c-clawgrab-v6-bc-32k", "name": "PicoVLA-C, cloned for longer", "how": "32,000 updates, wider network",
   "reference": {"seeds": [72.0, 72.8, 66.8, 70.0, 74.4], "mean": 71.6, "low": 67.9, "high": 73.9},
   "random": {"seeds": [15.2, 17.0, 14.8, 18.6, 15.8], "mean": 16.0, "low": 14.9, "high": 18.1}},
  {"model": "picovla-d-clawgrab-v6-bc", "name": "PicoVLA-D, cloned", "how": "8,000 updates",
   "reference": {"seeds": [64.2, 66.0, 67.0, 67.0, 68.8], "mean": 66.7, "low": 64.8, "high": 68.2},
   "random": {"seeds": [5.2, 3.0, 4.4, 7.4, 5.2], "mean": 4.9, "low": 3.5, "high": 6.7}},
  {"model": "picovla-d-clawgrab-v6-bc-nofilm", "name": "PicoVLA-D, cloned without FiLM", "how": "8,000 updates",
   "reference": {"seeds": [62.8, 59.0, 59.8, 47.2, 38.8], "mean": 55.3, "low": 41.6, "high": 61.8},
   "random": {"seeds": [6.8, 3.0, 4.4, 5.2, 3.2], "mean": 4.3, "low": 3.1, "high": 6.3}},
  {"model": "picovla-c-clawgrab-v6-bc", "name": "PicoVLA-C, cloned", "how": "8,000 updates",
   "reference": {"seeds": [36.4, 41.6, 35.4, 42.8, 36.4], "mean": 38.1, "low": 35.7, "high": 42.4},
   "random": {"seeds": [10.0, 13.2, 8.6, 13.6, 11.8], "mean": 11.7, "low": 9.1, "high": 13.5}}
];
