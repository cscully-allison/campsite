# Hypothesis Annotations — Combined Run (2026-08-25)

Compiled from `corrections.json` (`_annotation` field) in each hypothesis directory.

---

## H01 · Aurora · Systems Administrator · Data · Firm

**Hypothesis:** Among jobs in QUEUE_NAME ∈ {tiny, nre-priority, diag, debug, lustre_scaling}, median QUEUED_WAIT_SECONDS differs by QUEUE_NAME.

**Annotation:**

IR: Clear introduction of uncertainty into the final visualization with bootstrap CIs when there was no to undefined uncertainty in the IR. Inequality encoded directly as a relative to a pooled median target shown with red dotted line. The uncertainty helps to make this claim slightly more interesting rather than stating no median is EXACTLY the same as the pooled reference.

Plotting error where labels intersect with the CIs and legend.

No IR: The NO IR intuits a Kruskal–Wallis as a test for the semantics of the natural language hypothesis, drifting in uncertainty and modeling where there was none or where it was underspecified. There may be something to say about how this LLM is throwing everything that could be helpful at the viewer. This is a better test of what this hypothesis is getting at, but does evidence (positive) semantic drift.

---

## H02 · Aurora · Systems Administrator · Procedure · Firm

**Hypothesis:** A Kruskal–Wallis test on QUEUED_WAIT_SECONDS across QUEUE_NAME ∈ {tiny, nre-priority, diag, debug, lustre_scaling} will reject equal queue-wait distributions at α = 0.01.

**Annotation:**

IR: Throwing abundant information at the viewer again. We have the queued wait distribution by queue to get the intuition of how similar our queue waits are and then a chart explicitly labeled "the KW comparison". Mean ranks vs overall mean rank.

In the code we see that the LLM was trying to do a rank-based ANOVA which is roughly equivalent to a KW test. The drift in semantics here appears more biased towards this construction of a KW test and this seems to have been problematic as it eschewed using a library for this.

IR doing the context + direct answer model again.

---

## H03 · Aurora · Systems Administrator · Data · Partial

**Hypothesis:** Calendar weeks whose job count is above the 75th percentile of weekly job counts have a higher EXIT_CODE != 0 rate than all other weeks.

**Annotation:**

Extremely similar charts between the two representations. First time that has happened yet.

I'm not entirely sure this is the best way to show this hypothesis. With the error bands it does look like there is no significant difference between the two although the mean of the busy group is noticeably lower.

The IR seems to introduce more uncertainty with the inclusion of error bands (if that's what they are). CI, IQR? Who knows, they are unlabeled outside of the coloring distinction. (It's on hover: line is mean and bars are CI_low and CI_high (0.05, 0.95) presumably). Significant introduction of uncertainty. It's not clear that there is anything in the IR that would cause this propagation of uncertainty from what I can tell. Maybe just the formalism.

No IR: Logistic regression expressed but not plotted. Bands were attempted but not plotted (Visualization Error).

---

## H04 · Aurora · Systems Administrator · Procedure · Partial

**Hypothesis:** A Bayesian binomial model of EXIT_CODE != 0 by ALLOCATION_AWARD_CATEGORY will assign posterior probability > 0.80 that at least one category differs from Discretionary by at least 2 percentage points.

**Annotation:**

***NOTE: Conditions on this one for the IR is super weird!***

IR VIS: Such a weird representation, but this seems to come from translation issues which propagated from the use of the thorn character in the `@e.gap` expression. It's easy to see why this may have propagated issues in generating a meaningful visualization. However it seems that the semantics were mostly captured but in a very different phrasing. There is also no explicit partitioning in the IR, but it is also kind of implied in the IR.

The second visualization for the IR VIS is as close to a "just give me the results of the test" as you can get while still outputting a visualization.

No IR: A much better visualization for answering this hypothesis, and capturing the magnitude of differences between different categories.

Idea: We made the IR sufficiently expressive to code the NL but the IR is losing information anyway. Getting the expressiveness right seems to have been necessary to give a fair evaluation but was not able to manage faithful translation.

---

## H05 · Kestrel · Systems Administrator · Data · Firm

**Hypothesis:** Among partition ∈ {standard, short, shared, gpu-h100}, median queue_wait differs by partition.

**Annotation:**

IR Condition: This is a great example of an omnibus test being interpreted as a pairwise test which would be better for the more narrow interpretation of this task but does not support the exploratory task implied by a "differs by" clause. Much less uncertainty and modeling propagated in this case.

No IR: This is the more straightforward omnibus interpretation. There is no pooled median or other target indicator of similarity that may imply a statistical test. The LLM did do a chi-squared test though and did not encode the results outside of text up top.

---

## H06 · Kestrel · Systems Administrator · Procedure · Firm

**Hypothesis:** A Kruskal–Wallis test on queue_wait across partition ∈ {standard, short, shared, gpu-h100} will reject equal queue-wait distributions at α = 0.01.

**Annotation:**

IR: Visualization broken in several places. But again there are so many visualizations it appears as though it hoped one would work. Visualization B seems to "B" :p the one that worked out for it. Just barely. Looks like this is a case where the LLM put a space in the name of a field in a dataframe "observed p_value". It was trying to build up some PDFs which is interesting although they did not materialize.

08.26.26: Attempts to rectify this issue did not seem to fix it. So I am uncertain what caused this problem. It is likely tied to color encoding choices.

No IR: (Almost) rainbow color map! With a gradient legend even though the domain of encoded mean ranks is 4 numbers. This visualization is really compounding the "bad" visualization design choices. The black rules look like annotation lines too. On top of this, the distributions are only captured with CIs making the bar encodings interesting choices. The mean rank is not that important to me to just visually test this hypothesis; but also, a visualization may not be needed either. It does convey more of the implied omnibus element though by showing me HOW they are different. A summary statistic will not tell me much about how these four categories differ.

The no-ir did not use statsmodels and implemented the model itself.

Together these are the two worst visualizations I have seen thus far.

---

## H07 · Kestrel · Systems Administrator · Data · Partial

**Hypothesis:** Among the five most frequent partition values by record count, the proportion of jobs with state_simple = NODE_FAIL differs by partition.

**Annotation:**

IR: This is a really clear example of how the thorn may be a double-edged sword when removed from the context of the original natural language representation of a hypothesis. The LLM struggled to convey "most_frequent by job count" in the semantics of the grammar, which should be possible but there may be constraints on what can be expressed on the right-hand side of a predicate expression. It used the ᚦ semi-correctly in our design as an escape hatch, however the filter was fairly ambiguous. It may just not have known how to summarize "most frequent partitions" as a function of job counts. This was too vague for the code generator and it read the IR as suggesting it filter for a semantically opposite set (partitions with small job counts ≤ 5) which is a NULL set on this dataset. More scaffolding is required to allow for encoding natural language semantics in the function name instead of a ᚦ. This hurts the formal boundedness of the grammar however and highlights a tension between making a usable grammar and sound grammar in the formal sense.

The comment did preserve the ambiguity implied by the thorn and code generation recovered thanks to this catch by assuming we want to exclude small samples from our test. Something to say about intentional ambiguity leaving room for error recovery here despite being the source of the error. Also, the final visualization is usable to test the hypothesis.

Also I don't know where Standard Deviation came from either. The LLM really messed up on this one.

There will be a lot of drift with this one.

No IR: Basically the same visualization as the IR but with the correct filter over the dataset (which is of course a critical component). This one does add confidence intervals however which leads us to identify that the difference between standard/standby and shared may not be significant, provoking a more focused deeper analysis on these two. A pairwise hypothesis may have been more meaningful here and also in all "differ by" examples.

---

## H08 · Kestrel · Systems Administrator · Procedure · Partial

**Hypothesis:** A logistic regression for state_simple = TIMEOUT, using partition and hour ∈ {0,…,23} as predictors, will have at least one partition coefficient with a 95% confidence interval excluding 0.

**Annotation:**

The IR condition did not capture that the target was specifically state_simple = TIMEOUT. It had the opportunity to pass this information through with the use of a variable name or function wrapper but did not do so. The design between the two visualizations both directly encode answers to the question. For some reason the IR condition evaluated and plotted more partition coefficients than the no-IR condition. Odd.

Their models behaved differently as well, with debug overlapping 0 in the IR and HBW overlapping 0 in the no-IR condition.

---

## H09 · GPU Node · Systems Administrator · Data · Firm

**Hypothesis:** For HOST = x3001c0s1b0n0, median GPU_TEMPERATURE_AVG exceeds the fleet median reference value of 38.5°C.

**Annotation:**

Very similar representations between both visualizations, although I would say that the IR version is a little bit more clear and mostly free of the occlusion errors that plague the No IR version. I also like the double encoding demarcating the above and below median fleet temperature with color and a rule. Both of these visualizations hallucinate distributions and uncertainty which is not even really latent in the hypothesis. Again I think this is a result of "hypothesis" == uncertainty vis in the corpus of examples Claude was trained on.

---

## H10 · GPU Node · Systems Administrator · Procedure · Firm

**Hypothesis:** A one-sample Wilcoxon signed-rank test of GPU_TEMPERATURE_AVG for HOST = x3001c0s1b0n0 against 38.5°C will reject equality at α = 0.01.

**Annotation:**

IR: Visualization cannot be rendered. A JSON parse error is somewhere in the codebase. Really cool use of the thorn in the predictors for the signed-rank test though. (Tweak: removing two superfluous calls to nonexistent libraries enabled the rendering of this visualization.)

No IR: Very clean and easy to understand version of this. Outputs a distribution in addition to the results of the test.

This highlights problems with the propagation of uncertainty into all produced visualizations generally.

---

## H11 · GPU Node · Systems Administrator · Data · Partial

**Hypothesis:** Hosts in the top decile of observation count have a higher proportion of hot readings, defined as GPU_TEMPERATURE_AVG ≥ 54.25°C, than all other hosts.

**Annotation:**

Interesting contrast between these two visualizations. They are both very similar however the IR is again showing evidence of "doing too much" and adding in more than was asked for. This is one of those deceptively complex hypotheses wrapped up in a small set of natural language utterances and it's possible that the verbosity of the IR is influencing the visualization to be equally "verbose" — "visual-bose". There is a lot of interesting information suggested by the direct encoding of hosts plotted by their hot share. Could foster easier selection and discovery of outliers.

Login nodes cool as cucumbers at the bottom there too. Helps to validate that the visualization is accurate.

A summary of the uncertainty is stated to be in the no-IR but it's not clearly plotted. May be broken. I see some black dots which may be CIs at the top of each bar.

---

## H12 · GPU Node · Systems Administrator · Procedure · Partial

**Hypothesis:** A mixed-effects logistic model for hot readings, defined as GPU_TEMPERATURE_AVG ≥ 54.25°C, with a random intercept for HOST, will estimate that the highest-risk host has a posterior median hot-reading probability at least 10 percentage points higher than the fleet-average hot-reading probability.

**Annotation:**

The No IR modeling is pretty different than the IR vis. The IR condition flattened out the details about the type of model and reduced a "mixed-effects" logistic model to just a logistic model. This is a clear case of the IR causing bad semantic drift. The logistic model in the IR case didn't even plot the login nodes. I don't know enough about modeling to consider why this might be the case.

In this case, structuring the input into an IR seems to have produced a more rigid output which does not drift significantly from the information in the IR but caused drift from the NL and produced a different model even if the visualizations are roughly equivalent.

The conclusions are the same however and the hypothesis is supported either way.

---

## H13 · Aurora · Performance Engineer · Data · Firm

**Hypothesis:** Median RUNTIME_SECONDS / NODES_REQUESTED is lower for jobs with NODES_REQUESTED ≥ 16 than for jobs with NODES_REQUESTED = 1.

**Annotation:**

IR Condition: Another "not-really-a-visualization but the direct answer to my question" visualization. But it is also supplemented with distributions showing the uncertainty in the dataset from which these medians are derived. And, the inclusion of the contrasting distributions tells an interesting story about the differences in the distributive shapes of high versus low node jobs.

The inclusion of the log scale on the IR representation is a very domain-sensitive hallucination that is desirable when reading HPC data.

---

## H14 · Aurora · Performance Engineer · Procedure · Firm

**Hypothesis:** A Spearman rank test between log1p(NODES_REQUESTED) and log1p(RUNTIME_SECONDS) for jobs with NODES_REQUESTED > 0 will estimate positive association with p < 0.01.

**Annotation:**

Oh look it's guidepost! :p With a line chart on top.

The IR really drifts from the express intent of the natural language hypothesis. Association (already tested by the rank test) is encoded in two tests, one producing a ρ and the other producing the QOI. The ρ is relegated to a predicate on the hypothesis that includes only significant correlations. The visualization does not seem to be plotting this. In the vis it seems like it normalized itself back to just communicating the results of the Spearman rank test and plotted everything out on a correct log1p scale.

The no-IR condition ended up encoding rank percentile instead of the original QOI which is just log1p(NODES) and log1p(RUNTIME). This is an error that produces a worse visualization.

---

## H15 · Aurora · Performance Engineer · Data · Partial

**Hypothesis:** Jobs with WALLTIME_SECONDS ≥ 5400 have median runtime fraction RUNTIME_SECONDS / WALLTIME_SECONDS < 0.50.

**Annotation:**

The IR condition captured the intent of the hypothesis much better than the no-IR which propagated double-plotting errors as it attempted to draw charts for both the ≥ and < condition. It created a contrast. This may be one of the only instances thus far I have seen where the qty type has shifted. Interesting for that reason alone.

This may be a good example of our original intent with this gambit, but may also just be a coincidence.

---

## H16 · Aurora · Performance Engineer · Procedure · Partial

**Hypothesis:** A segmented regression of log1p(RUNTIME_SECONDS) on log1p(NODES_REQUESTED) will estimate a post-breakpoint slope smaller than the pre-breakpoint slope, with the 95% confidence interval for the slope difference below 0.

**Annotation:**

Another example of visualization alignment between representations.

The no-IR condition conformed to the natural language hypothesis very well.

Both representations provided two visualizations. One showing the model results and one showing the direct answer to the hypothesis. This is the best approach to answering this hypothesis IMO as it answers the hypothesis directly and provides contextual information for how that answer relates to the source data. In the IR case there is a little bit of an expressiveness violation by plotting the result of a difference and the terms that make up that difference all on one axis. They are really two different types of values and their comparison on one plot is relatively meaningless. The IR condition encodes the difference more directly.

The encoding of slopes with the IR is much better as well.

---

## H17 · Kestrel · Performance Engineer · Data · Firm

**Hypothesis:** Among completed jobs, jobs with cpu_eff ≤ 0.030006 account for more than 25% of total cpu_energy_tdp_estimated_max_watt_hours.

**Annotation:**

Frequentistism is a curse on CPUs everywhere :p. But seriously — more inclusion of bootstrapped CI, just because the LLM can.

Ratio in the IR condition shown with a very nice encoding choice of a stacked bar chart making it immediately clear that the two pieces sum to the whole of our data! Although the no-IR condition conveys this with the y-axis encoding percentages, the stacked bar chart is more compelling in my opinion.

Again the IR condition seems to be working well in the non-modeling, non-statistics cases although these color choices are not my favorite. Collectively this is pointing to an idea that our grammar is deficient for expressing modeling and needs revision. Worth talking about for future work/discussion in the paper.

Both visualizations interpret the ratio contrast as < 0.03 and > 0.03, instead of 0.03 vs all. Is this semantically equivalent? I will need to ask Alex.

---

## H18 · Kestrel · Performance Engineer · Procedure · Firm

**Hypothesis:** A Mann–Whitney U test comparing queue_wait for completed jobs with cpu_eff ≤ 0.030006 versus cpu_eff ≥ 0.922936 will reject equal distributions at α = 0.01.

**Annotation:**

Basically the same visualizations once again. I think there appears to be less divergence in the design of the visualizations for hypotheses that are about statistical processes vs ones about the data. The IR does not have an explicit y-axis (for shame!)

Our modeling syntax was not so deficient here but the IR is still weird. I have no idea how the LLM intuited from this that we wanted a test between the two groups that are filtered on. The filter itself just defines one group of data conceptually that is the union of the more efficient and less efficient set. There must be a semantic implication in the use of Mann–Whitney U test that makes this construction tractable. **It feels like the LLM cuts corners where it can when constructing the IR sometimes.**

On the domain question: More efficient jobs have a higher queue wait time? That is a crazy finding to me and seems like it drives a legitimate research question! I want to see if this bears out with more data — this is only one month of Kestrel data. If this is consistent across a whole year :O. The queue is not aware of the efficiency of a job in advance, so what characteristics result in these jobs having higher wait times? Are more efficient jobs more likely to be larger? I think I will send this to Kevin to follow up on.

---

## H19 · Kestrel · Performance Engineer · Data · Partial

**Hypothesis:** Within partitions whose name contains "gpu", jobs with gpus_requested > 1 have lower median cpu_eff than jobs with gpus_requested = 1.

**Annotation:**

OOOH interesting ambiguity here. Does "within" mean stratified within EACH GPU partition, or does this mean we are defining a group that is the union of all partitions whose name contains "GPU"? I really like the stratified interpretation as it gives me much more information and answers the same question, but maybe more subtly.

The trend of IR being good at hypotheses about the data vs bad at hypotheses about statistical methods continues.

---

## H20 · Kestrel · Performance Engineer · Procedure · Partial

**Hypothesis:** A robust regression among state_simple = COMPLETED jobs of log1p(cpu_used) on log1p(processors_req) will estimate a slope below 1, with the 95% confidence interval upper bound below 1.

**Annotation:**

IR condition gives context + focused answer. The answers are different because the IR condition did not carry forward the log1p — for some reason it took log1p to be a thorn instead of a normal function. This suggests problems with the thorn as a laziness escape hatch for the LLM.

I think we need more hypotheses about failed jobs in our corpus, for the future possibly.

Conversely, the no-IR condition encoded this in a way that I might expect this to be displayed but did not display a p-value or give me some explicit indicator that the hypothesis was confirmed or rejected. I can see that the slope is less than one thanks to the threshold provided though! I really like the no-IR encoding choices.

---

## H21 · GPU Node · Performance Engineer · Data · Firm

**Hypothesis:** Readings with GPU_UTILIZATION_AVG ≥ 98.5 have median GPU_POWER_USAGE_AVG > 221.9125 watts.

**Annotation:**

Very concrete visualization, injected uncertainty in the form of a distribution as per usual. But I am now seeing an emerging pattern of an exploratory-style visualization accompanied with a task-focused style visualization. An interesting trend. There seems to be a tension in how the LLM generates vis where the propagation of additional visualizations is not random but instead guided by a desire to inform the implied exploratory task suggested by use of a visualization at all, along with a desire to very pointedly answer the simple question being asked. This propagation of additional visualizations occurred in both conditions in this case, but I need to look back and see if it is more commonly associated with one condition or the other.

The visualization generation has been pretty consistent between both representations across the examples seen thus far.

The no-grammar condition here seems to have substituted a filter predicate for a contrast-style hypothesis. Interesting — the same data is there but now there is a contrast layered on.

Notes: Redundant computation, logical comparisons, incorrect use of the event structure — the uncertainty form does not seem to drift as much as the quantity.

Emergent virtues of LLM-assisted visualization authoring: show more than is strictly needed so there is room to be surprised, giving uncertainty even if you don't ask for it. Can level up the analysis of the non-specialist. Understanding risks and benefits systematically.

---

## H22 · GPU Node · Performance Engineer · Procedure · Firm

**Hypothesis:** A Spearman rank test between GPU_UTILIZATION_AVG and GPU_POWER_USAGE_AVG will estimate positive association with p < 0.01.

**Annotation:**

Finally an example of the IR making an accurate translation in a statistical method type hypothesis thanks to no errors with log1p or similar in the model specification. The tabular summary of the results is a nice addition, again matching the pattern (context vis + focused task-based vis). I like that the LLM finally said "your task is too focused and all you want is a summary, here it is."

I don't know enough about this specific test to understand if the correlation aspect is needed or if the test itself tests correlation.

I don't know which visualization is more accurate. They take different approaches to plotting the x-axis. Why is percentile rank relevant here?

Domain focused comment: This is a beautiful little visualization showing how GPU_POWER_USAGE scales with utilization. There is a clear step function here that I would not have expected to see. Between 50 and 52–56 and then it levels off again. Interesting trend, may be worth following up on as to why this is the case. Perhaps a systems researcher can help contextualize this further.

---

## H23 · GPU Node · Performance Engineer · Data · Partial

**Hypothesis:** For host-hour aggregates derived from HOST and TIMESTAMP, host-hours with median GPU_MEMORY_UTILIZATION_AVG ≥ 24 have higher median GPU_POWER_USAGE_AVG than host-hours below 24.

**Annotation:**

Contrast of distributions. Really pretty and simple vis that encapsulates a lot of information. This is exactly the type of hypothesis which I would expect the IR to manage better than the no IR. No IR seems to have done fine though and smoothed out the histogram-like distribution into a PDF. Interesting choice to arrive at the same thing. Arguably the encoding of density on the y-axis with the no-IR condition is a more meaningful abstraction than "host-hour" cells, which are more of an intermediate abstraction required to group the data into workable chunks. However, the hypothesis is about host-hours explicitly so this is a loss of information and could cause confusion if we forget what density refers to.

I should look through the labeling conventions. In this case, and I think some others, the IR representation seems to produce more natural language labeling that eschews directly encoding the variable name.

---

## H24 · GPU Node · Performance Engineer · Procedure · Partial

**Hypothesis:** A generalized additive model of GPU_POWER_USAGE_AVG as a function of GPU_UTILIZATION_AVG will show nonlinearity by a likelihood-ratio test against a linear term at α = 0.01.

**Annotation:**

I have no way to assess the accuracy and applicability of these charts. And they are very different. The no-IR chart seems more intuitive for me to understand but maybe the IR chart conforms to some convention I am unaware of.

Both clearly reject the hypothesis in text. We do not see an example here of a context + focused visualization like other hypotheses.

The chi-squared test in the no-IR condition seems to have broken and produced a NaN p-value. Maybe a poor choice of test or a code issue. I'm unsure.

---

## H25 · Aurora · Systems Researcher · Data · Firm

**Hypothesis:** The distribution of REQUESTED_CORE_HOURS is heavy-tailed by the criterion max / Q3 > 10000, using max = 12617427.609088 and Q3 = 327.11104.

**Annotation:**

I like the reference included that contextualizes what a light tail should look like in the no-IR condition. It supports an intuitive understanding of the hypothesis. Also I see why it is talking about the tail. The terminology in the title is very technical however — "empirical survival" is quite the phrase if the hypothesis asker did not understand that they were doing a survival analysis. The no-IR chart actually encodes a lot of very arcane info at a glance.

Both cases again evidence the contextual information + task-focused vis approach. The no-IR just gave the text; the IR attempted to show the difference between the observed ratio and threshold but the x-axis broke somewhere along the way. Maybe log scale issues? I can't tell quickly.

---

## H26 · Aurora · Systems Researcher · Procedure · Firm

**Hypothesis:** A Hill-tail estimator applied to positive REQUESTED_CORE_HOURS above 327.11104 will estimate a Pareto tail index below 2, with a 95% confidence interval upper bound below 2.

**Annotation:**

The plots encode similar data but seem to be flipped, with the majority of the first one below the Hill index and the majority of the second above the index. I'm not sure how to assess which one is more correct. A Hill index is a statistical test and doesn't appear to be stochastic so I am uncertain how the results can be so different.

The test in the first vis appears to be one per K while the second assesses only the final K.

Most other uncertainty encoding choices and other choices are basically the same between the two. This is also a case of the vis generation recovering from deficiencies in the IR generation, because the IR just encoded semantics in the variable names and chose not to use modeling syntax.

---

## H27 · Aurora · Systems Researcher · Data · Partial

**Hypothesis:** Daily job counts grouped by QUEUED_DATE_ID are overdispersed, with variance greater than 5 × mean.

**Annotation:**

Good example again of the context + focused visualizations.

The no-IR doing too much in the modeling department compared to the IR condition. Also the IR condition did an interesting bit of algebra to make an equivalent claim to the hypothesis, but one that places all the computational operations on the LHS of the Q C R hypothesis structure. The hypothesis becomes a ratio contrast with that, but it still expresses the claim accurately. There is some loss of information in the context view however because the 5×mean threshold is lost, but the targeted vis still captures the specific test. The no-IR condition does the same thing and also plots the ratio of the variance to mean.

---

## H28 · Aurora · Systems Researcher · Procedure · Partial

**Hypothesis:** A two-component mixture model for log1p(RUNTIME_SECONDS) will have BIC at least 10 lower than a one-component lognormal model.

**Annotation:**

Comparisons of BIC. The IR generation recovered nicely from our observed grammar deficiencies to encode the log1p information in the name of the variable. It is good at recovering from some semantic drift caused by errors in grammar specification.

Visualizations between both are mostly the same. The IR includes the mixture components and frames everything as a high-level question: "Is job runtime bimodal?" An interesting example of how the LLM unpacks the IR to extract semantic information.

I like the look of the no-IR a bit better but it does not encode the specific test in a visualization — it just places it on the vis in text, which is actually a better encoding because the IR condition's supplemental vis makes no sense and is hard to read.

---

## H29 · Kestrel · Systems Researcher · Data · Firm

**Hypothesis:** The most frequent user_hash, c6b628f, accounts for more than 15% of all records.

**Annotation:**

This one is a pretty direct visualization and very similar between the two representations. The no-IR condition shows more users for reference.

---

## H30 · Kestrel · Systems Researcher · Procedure · Firm

**Hypothesis:** A chi-square goodness-of-fit test of monthly state_simple proportions will reject a stationary state distribution across month at α = 0.01.

**Annotation:**

A rare case of IR and no-IR diverging in supplying the context + focused visualizations. The heatmap is replicated almost 1:1 between the IR and no-IR but the change between observed states between months is also supplied. This is also another example of the IR condition inexplicably encoding a more semantically rich description up top to summarize the whole visualization. Both VIS are given the same prompt except for the middle bit of content to be visualized, so this is a fascinating divergence.

A linear interpolation may be an expressiveness violation here — implying that changes between months are trends and not just independent events. But viewing them as trends is both a natural and logical way of summarizing changes over time. I would like to see this plot with many months instead of just 2.

---

## H31 · Kestrel · Systems Researcher · Data · Partial

**Hypothesis:** The distribution of nonmissing queue_wait is heavy-tailed by the criterion max / Q3 > 100, using max = 10064936 and Q3 = 29497.

**Annotation:**

Very different visual encodings between the two visualizations. The IR stripped away a lot of honestly useless info — the direct encoding of the max and Q3 values and the caveat about non-missing. I think it is assumed that a statistical test will strip out missing values as a regular step of data analysis.

Again the IR encodes more semantic data in the title compared to the no-IR. This is another example of a context + focused answer split with the IR showing this structure and the no-IR opting for one visualization that answers everything. I think that the no-IR is probably a more standard visualization for assessing a heavy tail in a survival analysis. The design choices here could work very differently for different groups of users. I suspect the Systems Researcher would be more amenable to the no-IR while a systems admin would like the IR more.

---

## H32 · Kestrel · Systems Researcher · Procedure · Partial

**Hypothesis:** A two-regime hidden Markov model for daily median queue_wait will have WAIC at least 10 lower than a one-regime baseline.

**Annotation:**

IR Condition: Wooo finally a convergence for the IR condition! And not supported! Basically same outputs for both. More visualizations for the IR condition. Significant context showing the regimes as well. One regime works so much better. It's probably why the model does not converge.

There is an insane amount of variance in how these two models come out. But I appreciate that MCMs are inherently random so that is showing a lot.

Overall though we see similar encodings between both with the context + focused QA view. The context view is interesting showing probabilities of a day landing in one regime over another (presumably High wait vs Low). Maybe this would do better with more than one month's data. I will pass this along to Kevin though and see what he thinks.

The no-IR condition re-states the question but the IR condition again seems to distill it down to something more natural language-y.

---

## H33 · GPU Node · Systems Researcher · Data · Firm

**Hypothesis:** The interquartile range of GPU_UTILIZATION_AVG is at least 90 percentage points, using Q1 = 0.0 and Q3 = 98.5.

**Annotation:**

At a glance, the visualizations are mostly the same design but the IR vis seems to be a little bit prettier and evidence fewer rendering errors. The IR condition is not encoding an easy-to-understand summary of the hypothesis and is encoding the requested computation directly. It encodes the entire IR in the title, which could be confusing if the IR is used as a true intermediate representation intended to be hidden from view.

The no-IR condition has no legend and also has some overplotting errors.

The structure of the IR seems to be correlated with a more structured visual output. It seems like it guides the LLM in generation by listing out the relevant elements of the hypothesis, or perhaps allows for greater structured hallucination. IDK.

This hypothesis feels like it is missing a clause. The IQR is 90 percentage points of what? Presumably 90% GPU_UTILIZATION_AVG but why would the phrasing not be "90% is within the IQR"? Although this was caused by our partial vagueness criteria this is the type of underspecification I would expect to be caught in a human-in-the-loop specification process.

Both visualizations agree that this is not supported.

---

## H34 · GPU Node · Systems Researcher · Procedure · Firm

**Hypothesis:** Hartigan's dip test on GPU_UTILIZATION_AVG will reject unimodality at α = 0.01.

**Annotation:**

Both of these visualizations are very uninteresting. Another example of the IR having the context + focused views. The no-IR just directly answers the question, no context. I like the choice made by no-IR to add the distribution so that I can make an intuitive assessment of unimodality. It looks bimodal with the bumps at the beginning and end of the utilization spectrum. Although the title for the IR is a direct encoding of the IR it does also provide a natural language description below it. The no-IR has less information.

This hypothesis feels like a test one wouldn't even perform on this data as a hypothesis and more like a due-diligence check before using some other model. Overall feels silly to visualize.

---

## H35 · GPU Node · Systems Researcher · Data · Partial

**Hypothesis:** In host-hour aggregates derived from HOST and TIMESTAMP, at least 40% of host-hours fall into edge-utilization regimes defined as median GPU_UTILIZATION_AVG ≤ 5 or ≥ 95.

**Annotation:**

IR encoding a meaningful summary in the titles of the charts. The no-IR is a little more technical, slightly more difficult to parse as a non-expert. IR providing context with the focus and no-IR answering the very focused question.

This is an interesting summary of the extreme utilization regimes the GPUs evidence. I'm sure that the admin would not like this distribution.

---

## H36 · GPU Node · Systems Researcher · Procedure · Partial

**Hypothesis:** A two-component Gaussian mixture model on standardized GPU_UTILIZATION_AVG, GPU_POWER_USAGE_AVG, and GPU_TEMPERATURE_AVG will have BIC at least 10 lower than a one-component Gaussian model.

**Annotation:**

Last one, pre-pickups. This is a really different set of VIS, maybe the most divergent in terms of provided visualizations, although the top two vis are really just showing the same thing. The right vis is the most direct encoding of the research question however.

The context visualization is a cool rendering of what two components have been learned from the dataset with the two-component model. It reflects what was shown in the prior vis very clearly — that the majority of data is low GPU utilization. This does flatten out the high utilization component into "the rest". Probably a 3 or 4 component model would fit this data better. But it is also trained on three variables while only two are plotted in the context view.

The no-IR answers the question very directly.

IR captures the standardized element of the model training even though the IR omitted that detail.
