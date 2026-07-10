Target Prioritisation from Gene Lists (Actionability)
Properties
🟡 Moderate
drugability, actionability scoring, translational oncology, target prioritisation
ST01
Ranks candidate genes/mutations from any track's output by actionability and druggability evidence.
The challenge
This track is about helping comparative oncology live up to its translational potential. Comparative oncology studies often end in a gene or variant list, but none of them say what to actually do with that information. How do we prioritise the findings that have the most actionable potential for human cancer therapeutics?
This track closes that loop by developing a tool to provide an actionability score to genes or variants identified by comparative oncology studies. Could we take a gene/variant list from anywhere and rank candidates by actionability, combining multiple lines of evidence rather than any single score? Machine learning could play a role here too, for instance by learning to combine the evidence types below into a single score rather than relying on hand-set weights.
More broadly, this track is about turning an interesting cross-species finding into something with a plausible route towards the clinic or drug discovery, rather than stopping at 'here's an interesting gene'.
Potential scoring inputs (combinable, not all required)
Conservation/functional impact score at the mutated position
Whether the position falls in a known functional domain
OncoKB/COSMIC actionability tier for the human ortholog (existing drugs, clinical trial status)
Literature support - could plug directly into Track 10's extracted evidence table
Druggability databases: Target Central Resource Database and synthetic lethal partner databases (both used in the feline oncogenome paper's own actionability analysis, providing a ready template)
A machine learning layer (e.g. a gradient-boosted tree or a simple neural ranker) trained on previously validated actionable genes/variants to learn how to weight and combine these evidence types into a single score, rather than relying on a fixed, hand-tuned formula
Suggested deliverable: a tool that takes a gene/mutation list as input and outputs a ranked, justified shortlist, with each gene's score broken into its component evidence types so the reasoning is transparent rather than a black box.
Realistic 2-day target: a working ranking tool tested on at least one real gene list from another track (e.g. ESL-PSC output, or the feline/canine datasets) as a worked example.