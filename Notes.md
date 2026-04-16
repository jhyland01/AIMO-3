Last years winning solution: 

https://www.kaggle.com/competitions/ai-mathematical-olympiad-progress-prize-2/writeups/nemoskills-1st-place-solution-nemoskills

https://arxiv.org/abs/2504.16891

since then they have released a new nemotron model:

https://arxiv.org/html/2512.20848v1

This years details:

Overview

The goal of this competition is to create open-source algorithms and models that can solve olympiad-level math problems written in LaTeX format. Your participation will help to advance AI models’ mathematical reasoning skills and drive frontier knowledge.

Start
4 months ago
Close
13 days to go
Merger & Entry
Description

Note: This is the third AIMO Progress Prize competition. It builds upon the first AIMO Progress Prize competition, which was won in July 2024 by Project Numina and the second AIMO Progress Prize competition, which was won in April 2025 by Nvidia’s NemoSkills team. This third competition features a significantly increased problem difficulty, new submission format, expanded prize pool, industry-leading compute resources for participants, new auxiliary prizes to reward community contributions, and updated rules for using open-source LLMs.

The ability to reason mathematically is a critical milestone for AI. Mathematical reasoning is the foundation for solving many complex problems, from engineering marvels to intricate financial models. However, current AI capabilities are limited in this area.

The AI Mathematical Olympiad (AIMO) Prize is a $10mn fund to spur the open development of AI models capable of performing as well as top human participants in the International Mathematical Olympiad (IMO).

Recent breakthroughs demonstrate AI achieving human-level results on IMO problems. Closed-source models achieved gold medal performance at the 2025 IMO, demonstrating that frontier AI systems are now capable of solving the world's most challenging high school mathematics problems. Our "OpenAI x AIMO eval" in March 2025 revealed that commercial models could solve 50/50 AIMO2 public leaderboard problems with sufficient compute—despite the highest Kaggle score being just 34/50. This demonstrates a significant gap between closed-source and open-source models in mathematical reasoning capabilities.

AIMO3 is designed to accelerate open-source progress and close this gap. The competition features 110 problems spanning algebra, combinatorics, geometry, and number theory, ranging from National Olympiad level all the way up to IMO standard—the pinnacle of high school mathematical achievement. All problems are entirely original, created by an international team of problem solvers to ensure zero risk of train-test contamination. They have been carefully designed to be 'AI hard', tested against current open LLMs' capabilities. They require genuine mathematical reasoning to solve, making answer-only testing as robust as possible (see Problem 10 in the Reference Problems PDF for a detailed discussion of this design philosophy).

Every problem is entirely original, ensuring zero risk of data contamination. Using this transparent and fair evaluation framework, the competition will help to strengthen the benchmarks for assessing AI models' mathematical reasoning skills. This latest AIMO Progress Prize competition offers an exciting opportunity to drive innovation in the field of AI for Math, while also fostering healthy competition and supporting open science.

Join us as we work towards a future where AI models’ mathematical reasoning skills are accurately and reliably assessed, driving progress and innovation.
Evaluation

During the submission period, submission notebooks are run only over the public test set and are evaluated by the unnormalized accuracy between their predicted labels and the ground-truth labels (i.e. number of correct answers).

After the submission deadline, submission notebooks will be run twice over the private test set and their predictions concatenated into a single submission file. We then evaluate submissions by a penalized accuracy score, as follows:

    If both predicted answers for a problem are correct, the score is 1 for that problem.
    If one predicted answer is correct and the other is incorrect, the score is 0.5 for that problem.
    If neither predicted answer is correct, the score is 0 for that problem.

A submission's overall score is the sum of its scores for each problem.

In this competition, every ground-truth label is an integer between 0 and 99999, inclusive. Any modulo calculation required is explicitly stated in the problem statement (e.g., "What is the remainder when is divided by ?"), meaning all problems have answers in this range without any further adjustments.

Note: This is a change from the first and second Progress Prizes, which used 3-digit answers with an implicit requirement to take your answer modulo 1000.

Answers may require basic computations, including modular arithmetic. For example, and . Additional examples of computations that may be required are provided in the Reference Problems PDF found on the Data page.
Submitting

You must submit to this competition using the provided Python evaluation API, which serves test set instances one-by-one in random order for the public leaderboard, and uses fixed, random order for the private leaderboard. To use the API, follow the template in this notebook.
Prizes
TOTAL FUND FOR PROGRESS PRIZE 3: $2,207,152
Prizes for Top-Ranking Teams in this Competition:

    1st Place: $262,144
    2nd Place: $131,072
    3rd Place: $65,536
    4th Place: $32,768
    5th Place: $16,384

Overall Progress Prize Winner: The Overall Progress Prize Winner shall be the highest ranking team that achieves a score of at least 47/50 on both public and private test sets. After any prizes for the five top-ranking teams have been awarded, the remainder of the total fund shall be awarded to the Overall Progress Prize Winner.

If a team is named the Overall Progress Prize Winner in this competition, the prize will be at least $1,589,248. If no team is named the Overall Progress Prize Winner in this competition, the remainder of the total fund shall roll over to the next competition, where the same prize allocation will apply.
Additional Prizes: $110,000

    Longest Leader Prize: $20,000
    Hard Problem Prize: $30,000
    Math Corpus Prize: $30,000
    Writeup Prizes: 2x $15,000

Longest Leader Prize: $20,000

Awarded to the team whose notebook(s) generates the best scoring submission on the leaderboard for the longest period of time between November 20, 2025 and February 2, 2026 11:59 PM UTC. The notebooks need to adhere to the same requirements and restrictions regarding licensing, reproducibility, and documentation to which the winning Submission is subject (see Competition Rules). The notebook(s) and any datasets used must be made publicly available at latest at February 9, 2026 11:59 PM UTC and kept public until the final Progress Prizes are awarded to the winning Teams at the end of the competition. In the event that a team has multiple public notebooks, each achieving the top leaderboard position at different times, those durations will be combined.
Hard Problem Prize: $30,000

Awarded to the highest ranked team(s) on the private leaderboard who solved the most difficult problem(s) in the private test set. Problem difficulty is measured by the average accuracy score across all selected submissions at the end of the competition, where average accuracy is calculated as described in the Evaluation section (accounting for both runs of each submission). For example, if the most difficult problem has an average accuracy of 1.7%, then the highest ranked team on the private leaderboard who achieved a full score on that problem will receive the prize. If multiple problems tie for "most difficult": We will identify the highest ranked team for each tied problem separately, and the $30,000 prize will be split equally among the winning teams. For example, if two problems tie for most difficult, each with its own highest-scoring solver, the prize will be divided into two $15,000 awards. In the event of a tie among notebooks, the tiebreaker will be based on submission time (first to submit).
Math Corpus Prize: $30,000

Awarded to the team who provides the most valuable dataset to the community for improving AIMO model performance.

Math Corpus Prize Requirements

    The dataset must be publicly released either on Kaggle or on HuggingFace prior to February 9, 2026 11:59 PM UTC. Teams must create a Kaggle Discussion post until this date that explicitly links to their dataset and tags it as an entry for the Math Corpus Prize. All eligible datasets will be judged according to the criteria below, and the highest scoring dataset will be awarded the prize.

    Your Kaggle Discussion post will be used to judge your dataset submission based on the criteria below, and your claims will be independently verified by the Host Team.

    The dataset must be in English.

    The earliest timestamped version of the dataset will be used for evaluation (later modifications will not be considered)

    The dataset is not allowed to exceed 5M datapoints, which is an upper bound on common datasets used by prior AIMO winners to fine-tune their models. Each datapoint is not allowed to exceed more than 100k characters.

    Each datapoint from the submitted dataset must come with an open source license that allows free dissemination of data.

Math Corpus Prize Evaluation Criteria:

    Data Novelty (25 points)
        Is the dataset distinctly unique from other datasets found on the internet? Minor modification are not considered novel. In particular, translations into English from other languages are not considered significant modifications.
        Describe what methods you used to ensure your dataset is novel, and note how your dataset does not overlap with prior submitted datasets.
    Format (25 points)
        Does the dataset comes in a format that makes it easy to handle and train a model?
        Does each datapoint contain rich metadata?
    Performance (50 points)
        Does the dataset improve mathematical reasoning and aid in improving model performance during the AIMO3. How so and how much?

Writeup Prize: $30,000 (2 awards x $15,000)

Awarded to the two best Solution Writeups from non-winning teams based on the below criteria.

Writeup Prize Requirements

    The Writeup should be an official Kaggle Writeup, attached to your submission within one week after the competition ended.
    It should mirror an academic publication about your submission, and include graphs that outline how your model was trained, the impact of different techniques and methods on performance, and how it could be further improved. (The arXiv post by the AIMO2 winners is a good reference paper in terms of academic standard: https://arxiv.org/abs/2504.16891)
    It should be limited to 30k words (which approximately corresponds to a 50-page paper), and split into a main section of not more than 5k words (approximately 10 pages), which outlines your methodology, and the remaining sections, which include the bibliography, examples, and any other materials that support the main section.

Writeup Prize Evaluation Criteria

    Clarity (10 points)
        Does the Writeup describe in detail the entire model creation lifecycle (including data collection, training, and benchmarking), as well as any model variants you explored?
    Ablation Studies and Variants (10 points)
        Does the Writeup contain information that pinpoints where the performance gains of your model came from? 
    Comparison with the State of the Art (10 points)
        Does the Writeup evaluate how your model (potentially split across types of reasoning modes or mathematical problems) compares to the state of the art for both open-weight and commercial models?
    Graphs and Charts (10 points)
        Does the Writeup contain well-designed visuals that clearly "tell the story" by illustrating your model's performance, training process, and key experimental results?
    Reproducibility (60 points)
        Is your write-up sufficiently detailed to easily allow the reader to reproduce the training of your model starting from the same artifacts (base open-weight models and data) that you started from? 

Timeline

    November 20, 2025 - Start Date.
    April 8, 2026 - Entry Deadline. You must accept the competition rules before this date in order to compete.
    April 8, 2026 - Team Merger Deadline. This is the last day participants may join or merge teams.
    April 15, 2026 - Final Submission Deadline.

As noted in the Evaluation section, selected submissions will be run against the private test set after the Submission deadline. Final results will be available shortly thereafter.

All deadlines are at 11:59 PM UTC on the corresponding day unless otherwise noted. The competition organizers reserve the right to update the contest timeline if they deem it necessary.
Code Requirements

Submissions to this competition must be made through Notebooks. In order for the "Submit" button to be active after a commit, the following conditions must be met:

    CPU Notebook <= 9 hours run-time
    GPU Notebook <= 5 hours run-time
    Internet access disabled
    Freely & publicly available external data is allowed, including pre-trained models
    Submission file must be generated by the API.

Submission runtimes have been obfuscated. If you repeat the exact same submission you will see up to 30 minutes of variance in the time before you receive your score.

Please see the Code Competition FAQ for more information on how to submit. And review the code debugging doc if you are encountering submission errors.
Upgraded Kaggle Hardware

We're excited to announce that we've added powerful new H100 machines to the AIMO hardware pool! See this page for more on these machines.

What you need to know:

    AIMO 3 Only - H100 are only available for notebooks attached to this competition, use of H100s for any other activity could result in moderation action (e.g. site suspension or account ban).
    No Internet - To help ensure these machines are reserved for competition use, all H100 sessions must have internet disabled.

Note on Language and Notation

All problems are text-only with mathematical notation in LaTeX. The following conventions are observed:

    , and packages are used. No other package is assumed.
    Variable names are given in math mode e.g. , , . letters may be used, e.g. , .
    Integers such as 1, 2 can be outside of math mode or inside. Large integers such as are in math mode.
    and environments may be used (with the latter using the conventions from the package).
    , , , , and may all be used for equations.
    No environments other than the ones mentioned above are used.
    , , can be used to continue a finite sequence or infinite.
    Multiplication can be represented by simple adjacency or using LaTeX command for or LaTeX command for .
    for an integer represents the factorial function (with ).
    , , are generally in math mode. Unless a base is explictly stated (e.g., $\log_{2}$), $\log$ refers to the natural logarithm.
    Fractions may be represented using or inline using .
    represents the absolute value of , e.g., .
    , where is a real number, represents the value
    Standard geometric notation is used such as the triangle with sides , , and . Standard notation is also used for angles, e.g., . Angles may be specified in degrees . Measures with no units should be assumed to be in radians.
    Standard trigonometric operators including , , may be used.
    Sets are denoted using standard curly bracket notation, e.g., .
    represents the integer part of the real number ie the greatest integer less than or equal to . represents the smallest integer greater than or equal to . for a single value refers to the fractional part of the real number ie .
    and may be used in conjunction with other LaTeX commands, e.g. producing .
    Overline notation represents the integer formed by the digits ,,, with , e.g. with , : and .
    is interpreted as the binomial coefficient, representing the number of ways of choosing elements from a set of size . We use the convention that and if .
    , and are used to denote the set of positive integers, integers, rational numbers, and real numbers, respectively (where positive means ). For an integer , the notation may be used to denote the set of integers .
    Standard notation for functions will be used such as where and are sets.
    We allow informal probability language such as: a point is chosen uniformly at random in the interval .
    The sum over the empty set is , and the product over the empty set is .
    For integers , , and , denotes .
    British or American versions of English can be used. Thus ''highest common factor'' means the same as ''greatest common divisor''.
    A prefix or subscript may be used to indicate features of a triangle associated with vertices. Thus triangle has three altitudes, and the one dropped from could be denoted the altitude through , the -altitude or the altitude . Similarly, for median lines.
    means 'is defined to be equal to'.
    Taxonomy is Bourbakist: equilateral triangles are isosceles triangles, squares are rectangles and rectangles are parallelograms.
    The word trapezium can mean different things in different countries. For the purposes of this competition, a trapezium is a quadrilateral with at least one pair of parallel opposite sides.

Please read this section carefully as there have been changes from the answer format used for AIMO2. We recommend looking through the reference problems to see examples.

    All answers must be reported as integers in the range to inclusive.
    All questions are worded so that the final answer will lie in this range (meaning any modulus required is explicitly given in the problem statement).
    For questions of the form: `What is the remainder when is divided by ?' where is a positive integer and is an integer, you should return the unique integer such that and .
    Answers may require basic computations, e.g. . This includes modular arithmetic, e.g. .

Partnerships and Additional Resources

The Hosts' aim is not just to run a competition, but to provide an ecosystem for it.

We thus have partnered with the Fields Model Initiative (supported by two organizations: the LLMC from the National Institute of Informatics in Tokyo and Benchmarks+Baselines from Vienna) and with Thinking Machines, which makes the Tinker service available.

These partnerships provide compute and API credits, respectively, to help contestants train/fine-tune their models. AIMO is the first large-scale Kaggle reasoning competition to provide significant support in this direction, enabling competitors to have a streamlined experience for training and competing with their models.

This addresses a significant pain point from previous AIMO competitions and a persistent issue of any large-scale competitions that focus on computationally expensive AI models, such as LLMs, as previous competitions were 1) skewed towards large labs with significant resources having an edge, and 2) skewed towards teams with strong engineering know-how, putting mathematicians keen on competing at a disadvantage.

Our partnerships solve both problems. AIMO3 levels the playing field by providing access to 128 H100 GPUs via the Fields Model Initiative (applications for more will be considered on a case-by-case basis), totaling hundreds of thousands of hours of compute we can offer to teams, and up to $400 in API credit for Tinker. Tinker abstracts away much of the engineering knowledge, making it particularly beneficial for mathematicians.

Because demand may exceed supply, an application process will be in place for both of these services, and applications will open later in December, with precise details outlined in the Kaggle Discussion forum. Because it is our goal to make these resources available to teams with the greatest promise to devise a strong reasoning model, factors beyond application time may be considered.
About the Hosts

XTX Markets is a leading algorithmic trading company and has over 200 employees based in London, Paris, New York, Mumbai, Yerevan and Singapore. XTX provides liquidity in the Equity, FX, Fixed Income and Commodity markets and trades over $250bn a day across markets.

XTX Markets' expansive research cluster contains 100,000 cores and 20,000 A/V100 GPUs and is growing. It also has 390 petabytes of usable storage and 7.5 petabytes of RAM. Alongside rich datasets and advanced technological infrastructure we are at the forefront of the crossover of finance and technology.

XTX Markets’ philanthropy focuses on maths and science education and research, alongside other areas such as academic sanctuaries, carbon removal and an employee matching programme. Since 2017, XTX Markets has donated over £100mn to charities and good causes, establishing it as a major donor in the UK and globally.

Dataset Description

The competition data comprises 110 mathematics problems similar in style to those of the AIME.

The answer to each problem is a non-negative integer between 0 and 99999, inclusive.

You should expect the problems to be roughly ranging in difficulty from a national Olympiad to the International Mathematical Olympiad (IMO), with some problems being slightly easier and some being slightly harder.

All problems are text-only with mathematical notation in LaTeX. Please see the Overview, Section Note on Language and Notation for details on the notational conventions used.

Although some problems may involve geometry, diagrams are not used in any problem.

The public test set comprises exactly 50 problems, and the private test set comprises a further distinct set of 50 problems. We also provide a selection of 10 problems for use as reference, called "reference data". A pdf with full solutions to the problems from the reference data can be found below. The problems in the private and public sets have been selected to balance both difficulty and subject area. Their difficulty and subject distribution is similar.
Competition Data

Please note that this is a Code Competition. You must submit to this competition using the provided Python evaluation API, which serves the test set question by question in random order. To use the API, follow the example in this notebook: AIMO 3 Submission Demo.

We give a few placeholder problems in the publicly visible test.csv file to help you author your submissions. These problems are not representative of the problems in the actual test set.

When your submission is scored, this placeholder test data will be replaced with the actual test data.
Private Set Rerun

Because of the limited number of problems available, we are taking special precautions to secure the test set against probing. Among other things, during the submission period, the test set will comprise only the 50 public set problems. Once the competition ends, we will rerun all model submissions twice on the 50 private set problems. The overall score is an average accuracy score as described on the Evaluation page. You should attempt to make sure your submission will complete successfully on the 50 new private set problems. This may mean ensuring your submission is robust to unexpected inputs, or managing runtime and memory usage. A submission must complete successfully on both private set reruns or it will not be scored.
Files

    reference.csv - Contains 10 problems for use as reference data.
    test.csv - Contains 50 problems. Please note that the problems visible here are only placeholders. Your submission will have access to the full set of problems during scoring.
    sample_submission.csv - A sample submission file in the correct format. See the Evaluation page for more information on the submission format.

Fields

    id - A unique identifier for each problem.
    problem - A LaTeX statement of the problem to be solved.
    answer - An integer from 0 to 99999, inclusive.

---

# Deep Review: AIMO-2 Winning Techniques vs Our Current Setup

## Summary of Last Year's Winning Solution (NemoSkills / NVIDIA)

### Data Pipeline
- **540K unique math problems** extracted from AoPS forums using LLM-based extraction/refinement
- **3.2M Chain-of-Thought (CoT) solutions** generated by DeepSeek-R1 and QwQ-32B (temp=0.7, top_p=0.95)
- Up to 32 solution candidates per problem; harder problems (identified by Qwen2.5-72B-Math-Instruct pass-rates) got more candidates
- Incorrect solutions filtered by answer verification with Qwen2.5-32B-Instruct
- Final training used 2.2M subset (DeepSeek-R1 only)

### Tool-Integrated Reasoning (TIR)
- Built iterative pipeline: fine-tune instruction-following model (LIMO) → generate TIR solutions → filter aggressively → repeat
- Produced 1.7M TIR solutions total
- Final TIR training used only **15K aggressively filtered samples** (by code execution count + answer correctness)
- TIR model learns to emit `<tool_call>` blocks, code gets executed in sandbox, output appended to generation

### Model Training Recipe (for Kaggle submission specifically)
- Base: **Qwen2.5-14B-Base** (not instruct, not reasoning — raw base model)
- Phase 1: SFT on 2.2M CoT solutions for **8 epochs** (1e-4 LR, AdamW, weight decay 0.01, 10% warmup → 1e-7)
  - Changed base RoPE to 500k for long reasoning
  - Batch size 1024, sequence packing + context parallelization (NeMo-Aligner)
  - **48 hours on 512 H100s** (could achieve 80% strength with 20% compute)
  - Weight averaging across different training stages for final CoT weights
- Phase 2: Lightweight TIR SFT on 15K TIR samples, 400 steps, constant LR 1e-5, last checkpoint (no averaging)

### Key Inference Innovations
1. **Model merging (CoT + TIR)**: Linear combination via mergekit: `CoT * 0.3 + TIR * 0.7`
   - Accuracy: CoT alone 62.9→76.2 (greedy→maj), TIR alone 66.8→80.1, merged 69.1→81.3
   - Merged model generates fewer tokens (12489 vs 15834) and fewer code executions (0.85 vs 2.73)
   - Best of both: strong reasoning + code ability but shorter and faster
2. **TensorRT-LLM** with FP8 quantization (1.5x vs BF16)
3. **ReDrafter** speculative decoding (Apple technique): 1.8x additional speedup, 3 tokens per LLM step at 65% acceptance
4. **Near-greedy sampling**: temperature=0, slightly varying outputs due to TRT-LLM batching behavior
5. **Dynamic time buffering**: 350s base per question, unused time goes to shared buffer, next question can draw up to 210s extra (560s max)
6. **Early stopping**: 4 of first 5 answers agree → cancel remaining generations; stop after 10/12 completions to avoid stragglers
7. **12 async generations** per problem via in-flight batching

### What They Tried But Didn't Use
- Stronger/larger models (generated too many tokens, timeout risk)
- Generative Solution Re-Ranking (GenRM) — memory + time overhead, not worth it for small sample counts
- Outcome Reward Model — diminished returns with long reasoning + TIR
- 7B models with ReDrafter (fast but lower accuracy)
- 32B CoT models (batch_size=8, score close to 14B)
- Smoothed buffer strategy based on remaining time (developed but not used in final submission)

### Key Insights from Comments
- Igor Gitman: "Best recipe would be large-scale SFT then RL to reduce tokens" — SFT with large dataset from powerful teacher works better for small models (DeepSeek-R1 paper also claims this)
- CV vs Public LB had large variance; Private LB tracked CV better
- Model scoring 23-29 on Public LB with DeepSeek-distill-14b; their trained models stabilized scores AND increased accuracy

---

## Nemotron 3 Nano (released since then) — Key Takeaways

- **Architecture**: Hybrid Mamba-Transformer MoE — 31.6B total / 3.2B active per forward pass (3.6B with embeddings)
- 128 routable experts, 6 activated + 2 shared experts
- **Post-training pipeline**: SFT → Multi-environment RLVR → RLHF
  - SFT: 18M total samples across math, code, tool use, chat, safety; 13K steps, BS=64, 256K context packing
  - RLVR: Synchronous GRPO, 128 prompts/step × 16 generations, BS=2048 (on-policy), max generation 49K tokens
    - Curriculum sampling: Gaussian target pass-rate shifts from easy→hard across training
    - Environments: competition math (DAPO+SkyWorks=121K), coding (22K), QA (135K), structured outputs (9K), IF (49K), long context (12K), tool use
  - RLHF: GenRM (Qwen3-235B-A22B trained with RL) + Group Relative Length Control to reduce verbose reasoning
- **Quantization**: FP8 PTQ (selective — keep self-attention + preceding Mamba layers in BF16, rest in FP8)
  - Minimal accuracy loss: AIME25 89.06→87.71, GPQA 73.04→72.47
- **Key benchmarks**: AIME25 no-tools 89.06, with-tools 99.17; beats GPT-OSS and Qwen3 on most categories
- **Math SFT data**: Refreshed responses with GPT-OSS 120B; also created tool-integrated TIR traces with GPT-OSS 120B as teacher
- **GenSelect** (generative solution selection): Model trained to identify best solution among candidates, outperforms majority voting
- **DPO for tool hallucination**: 50 training steps reduced hallucinated tool calls from 8.33%→0.7% on GPQA while improving accuracy

---

## Our Current Setup (43-50-aimo-3-gpt-oss-120b-weighted-entropy.ipynb)

### Model
- **GPT-OSS 120B** (117B total / 5.1B active MoE) — fine-tuned with QLoRA via Unsloth, merged to full weights
- Served via vLLM on single H100 80GB
- FP8 KV cache (`kv_cache_dtype = 'fp8_e4m3'`), model weights in auto dtype

### Inference Configuration
- **8 parallel attempts** per problem, 16 workers (Jupyter kernel pool)
- **128 turns** per attempt (multi-turn tool use)
- **256 batch size** for vLLM
- **Weighted entropy voting**: answers weighted by 1/entropy rather than simple majority
- **Early stop at 4 matching answers** (of 8 attempts)
- **Time budget**: 270s base, up to 900s for hard problems, 17400s total notebook limit
- **Context**: 65536 tokens
- Temperature 1.0, min_p 0.02
- **Prefix caching enabled**, async scheduling

### What's Good
- Tool-integrated reasoning with persistent Jupyter kernels
- Weighted-entropy answer selection (more confident = higher weight) — potentially stronger than simple majority
- Multi-turn code execution loop
- Time budgeting with adaptive allocation per problem

### Critical Gaps vs Last Year's Winner

| Dimension | NemoSkills (AIMO-2 winner) | Our Setup | Gap |
|---|---|---|---|
| **Model size** | 14B (fits easily on L4) | 120B (barely fits H100) | We have ~no KV cache headroom |
| **Training data** | 540K problems, 2.2M CoT + 15K TIR | Small LoRA fine-tune on ~350 distilled traces | Orders of magnitude less data |
| **Training compute** | 48h on 512 H100s (SFT) | Single H100 QLoRA | Massive gap |
| **Quantization** | FP8 weights + ReDrafter spec. decoding | Only FP8 KV cache | No weight quant, no speculative decoding |
| **Inference engine** | TensorRT-LLM | vLLM | TRT-LLM faster for single model |
| **Batch per problem** | 12 generations | 8 attempts | Slightly fewer samples |
| **Answer selection** | Majority vote (+ GenSelect explored) | Weighted entropy | Our method is interesting, untested at scale |
| **Model merging** | CoT + TIR linear merge | N/A (single model) | No mixing of capabilities |
| **RL post-training** | Not used (winner), but recommended | Not used | Both miss this |

---

# Improvement Plan

## Scenario A: Single H100 (What We Have Now)

### Priority 1: Data Quality (Highest Impact, Moderate Effort)
**Problem**: We have ~350 distilled traces. The winner used 2.2M. Even a 14B model trained on massive data beats larger untrained models.

**Actions**:
1. **Expand distillation dataset to 50K-100K traces**
   - Use a mix of teacher models: Claude Sonnet, GPT-4o, DeepSeek-R1 (via API or open weights)
   - Scrape/collect math problems from AoPS, NuminaMath, OpenMathReasoning (publicly available 5.5M dataset from NVIDIA)
   - Focus on olympiad-level difficulty matching AIMO-3 (national olympiad → IMO level)
   - Generate multiple solutions per problem, verify answers (filter incorrects)
   - Cost mitigation: Use open-weight R1-distill models locally or on cheaper GPUs first, reserve API budget for hardest problems
   
2. **Include TIR traces specifically**
   - Our model already does tool use — generate training data in the exact format it'll use at inference (with `<tool_call>` / code blocks)
   - Use GPT-OSS 120B itself or another strong model to generate TIR solutions
   - Filter to keep only traces with correct answers AND appropriate code use (1-5 code blocks, not excessive)

3. **Use OpenMathReasoning dataset directly**
   - NVIDIA released the full 5.5M dataset (CC-BY-4.0 license)
   - Contains CoT and TIR solutions to 540K problems
   - Can subsample relevant difficulty level + convert to our model's format

### Priority 2: Training Recipe Improvements (High Impact)
1. **Multi-epoch SFT instead of single-pass LoRA**
   - With 50K-100K examples, train for 3-8 epochs with weight averaging
   - Use learning rate warmup (10%) → cosine/linear decay
   - Higher LoRA rank (r=64 or r=128) if sticking with QLoRA, or consider full-parameter SFT using gradient checkpointing + DeepSpeed ZeRO-3
   
2. **Consider a smaller base model for single-H100**
   - **Qwen3-30B-A3B** or **Nemotron 3 Nano 30B-A3B**: Only ~3B active params with MoE
   - Much more KV cache headroom → larger batch sizes → more attempts per problem
   - NVIDIA showed Nemotron-3-Nano matches GPT-OSS on AIME25 with tools (99.17% vs 98.7%)
   - 14B dense model also viable: winner scored 34/50 private with 14B on L4 (weaker GPU!)
   - **Key insight**: spending the GPU memory budget on more parallel samples + longer context often beats a bigger model

3. **RL with GRPO after SFT**
   - Use verifiable rewards: check if `\boxed{}` answer is correct
   - Even minimal RL (DAPO-style, ~1K steps) can significantly improve over SFT alone
   - Winner regretted not using RL to reduce token count — we should learn from this
   - Framework: TRL's GRPO implementation works on single GPU with gradient accumulation

### Priority 3: Inference Optimizations (Moderate Impact)
1. **Switch to TensorRT-LLM** if compatible with our model
   - ~1.5x throughput vs vLLM with FP8
   - Inflight batching is more efficient for our use case (different problems, different code execution pauses)
   
2. **FP8 weight quantization (not just KV cache)**
   - On H100, FP8 weights + FP8 KV cache → ~2x memory savings on weights
   - More headroom for KV cache → support more parallel attempts or longer contexts
   - vLLM supports FP8 via GPTQ/AWQ; or quantize offline with AutoFP8

3. **Speculative decoding**
   - Train or use a small draft model (same architecture family, ~1-2B params)
   - 1.5-2x speedup on generation-heavy workloads
   - vLLM has experimental speculative decoding support

4. **Smarter time allocation**
   - Implement the smoothed buffer strategy: calculate budget based on time remaining / problems remaining
   - Allocate more time to problems where initial attempts show mixed answers (hard problems)
   - Cut time on easy problems where early-stop triggers quickly

5. **Increase attempts from 8 to 12-16**
   - Winner used 12; more samples = better majority voting / entropy weighting
   - Requires memory headroom (see FP8 quantization above)

### Priority 4: Answer Selection (Lower Effort, Potentially High Impact)
1. **GenSelect / Solution Re-Ranking**
   - Train or use a reward model to pick the best solution instead of voting
   - NVIDIA showed GenSelect significantly outperforms majority voting
   - Could use a smaller model as judge (e.g., 7B reward model)
   - Trade-off: needs additional GPU memory/time
   
2. **Refine weighted-entropy approach**
   - Current approach weights by 1/entropy which is interesting
   - Consider also weighting by solution length (shorter confident solutions may be better)
   - Consider confidence × consistency: answers that appear across multiple seeds with low entropy

---

## Scenario B: GPU Cluster Over 10 Days

With access to a cluster (assume 8-64 H100s for 10 days), the strategy changes dramatically.

### Days 1-2: Data Infrastructure & Collection
1. **Download and process OpenMathReasoning** (5.5M examples)
   - Filter to olympiad-level difficulty
   - Convert formats to match our model's chat template / tool-call format
   - Estimate: 200K-500K high-quality examples after filtering

2. **Generate additional TIR traces** (run in parallel across GPUs)
   - Use our base GPT-OSS 120B or DeepSeek-R1 as teacher
   - 4-8 GPUs for generation, each running vLLM serving the teacher model
   - Target: 50K+ new TIR traces on problems matched to AIMO-3 difficulty
   - Verify all answers computationally

3. **Scrape and curate fresh competition problems**
   - AoPS, recent math olympiad archives, synthetic problem generation
   - Use strong models to verify problem quality and answer correctness
   - Target: Add 10K-50K new unique problems beyond OpenMathReasoning

### Days 3-6: Large-Scale Training
1. **Full-parameter SFT** (not LoRA)
   - Use DeepSpeed ZeRO-3 or FSDP across the cluster
   - GPT-OSS 120B with full fine-tuning on 200K-500K examples
   - 3-5 epochs, weight averaging
   - Alternatively: train **two separate checkpoints** (CoT-only and TIR-only) for merging
   - Budget: 8-16 H100s for ~48-72 hours

2. **RL post-training (GRPO)**
   - Use remaining GPUs for rollout generation (vLLM inference) while training GPUs do updates
   - Environments: competition math problems with answer verification
   - Use curriculum sampling (easy→hard) as Nemotron 3 Nano team did
   - Target: 500-2000 GRPO steps
   - This is the single biggest gap between our setup and state-of-the-art

3. **Train on multiple model sizes in parallel**
   - GPT-OSS 120B (main bet)
   - Qwen3-14B or Nemotron 3 Nano 30B-A3B (backup, fits single H100)
   - Evaluate both on held-out competition math problems
   - Keep the one that scores better within Kaggle time constraints

### Days 7-8: Model Optimization & Merging
1. **Model merging experiments**
   - If trained separate CoT and TIR checkpoints: sweep interpolation weights (0.2-0.8 range)
   - Evaluate on held-out math problems (AIME 2024/2025, HMMT)
   - This improved winner's accuracy from 66.8 → 69.1 (greedy) — cheap experiment, high potential

2. **Quantization**
   - FP8 post-training quantization (PTQ) using reasoning SFT data for calibration
   - Benchmark accuracy vs speed trade-off
   - If using TRT-LLM: convert + optimize engine

3. **Speculative decoding setup**
   - Train ReDrafter head on our model's solution outputs (100K generated solutions)
   - Or distill a small draft model from our fine-tuned model
   - Expected: 1.5-2x throughput boost

### Days 9-10: Integration, Benchmarking & Submission Polish
1. **Comprehensive benchmarking**
   - Run on AIME 2024, AIME 2025, HMMT problems (256 problem eval set, same as winner used)
   - Test with different sample counts (8, 12, 16, 32) to find optimal N for 5-hour budget
   - Profile exact timing on Kaggle-spec H100 (if possible via Kaggle sessions)

2. **Inference pipeline tuning**
   - Optimize batch size, context length, time allocation per problem
   - Implement smoothed time buffer
   - Test early-stop thresholds (3/8? 4/8? 5/12?)
   - Ensure robust error handling for all 50 problems within time limit

3. **Ensemble strategy**
   - If two models (e.g., 120B + 14B) both fit: run the big model for hard problems, small model for easy ones
   - Or: use small model for initial fast screening, big model for unresolved problems
   - This was NOT done by the winner but could be powerful with the right routing logic

4. **Two submission slots**
   - Submit best single-model solution as Submission 1
   - Submit alternative (different model or different hyperparameters) as Submission 2
   - Private set runs twice → maximize chance that at least one run succeeds cleanly on all 50 problems

---

## Key Strategic Takeaways

1. **Data >> Model Size**: Winner used 14B with 2.2M examples and beat much larger models. Our 120B with 350 traces is the wrong trade-off. More data is the highest-priority improvement.

2. **Token budget is the real constraint**: 5 hours for 50 problems = 6 minutes average per problem. If the model thinks too long, it times out. RL to reduce tokens is the #2 priority after more data.

3. **Speed matters as much as accuracy**: On Kaggle, you need to fit within time. FP8 quantization + speculative decoding gave the winner ~2.7x effective speedup. Every speedup translates to either more attempts or more complex reasoning per problem.

4. **TIR is a huge advantage**: Problems requiring computation (modular arithmetic, combinatorics, checking cases) benefit enormously from code execution. Our notebook already has this — but we need training data that teaches the model *when* and *how* to use code effectively.

5. **Consider model size carefully**: On single H100, GPT-OSS 120B leaves almost no room. A 14B or 30B model with better training data might significantly outperform a barely-fitting 120B with poor training data. The winner proved 14B is enough to win.

6. **Variance is real**: On 50 problems, scores swing ±5 between runs. Robust inference (early stopping, time buffering, error handling) matters as much as raw accuracy. Always submit at least 2 different configurations.


## New info

1. As of 2/4/26 the gemma4 family of models have been released. These should be explored as a drop in for gpt-oss. They are smaller models, with 256k context. If they perform well or at least close to gpt-oss-120b then they could be a good option as we will have more time and compute available to run more iterations and achieve a better concensus.

2. Is there value in included some kind of injected prompt if after a certain number of tokens there has been no tool use? "I notice you haven't used any tools in a while, considering constructing the problem in python or using python to check your working."

3. https://github.com/ai-dynamo/flextensor