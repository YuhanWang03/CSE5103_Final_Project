# Speech script (EN / 中文)

Times assume about 130 words per minute (a slightly faster pace). Slides 1–12 total ≈ 10:30 (1,357 words); slide 13 opens the 5-minute Q&A. Same text as the slide speaker notes.

## 1. Title (0:25)

- Hi everyone, I'm Yuhan. My project is about learning when some of the labels are wrong.
  大家好，我是 Yuhan。我的项目讲的是：当一部分标签是错的时候，模型怎么学习。
- When a model makes mistakes, it's often not clear why.
  模型犯错的时候，我们往往不太清楚原因是什么。
- There are three possible reasons. The class can't represent the target, the sample is too small, or the labels are noisy.
  可能有三个原因：类表示不了目标，样本太少，或者标签有噪声。
- I wanted to pull these apart.
  我想把这三者分开来看。

## 2. Research questions (0:45)

- So I had three questions. But first, one formula I'll keep using.
  我有三个研究问题。不过先看一个公式，整个报告都会用到它。
- The error of a learned rule splits into two parts.
  学到的规则的误差可以拆成两部分。
- The first is the best the class can do.
  第一部分是这个类最好能做到的程度。
- The second is the extra error from a small, noisy sample.
  第二部分是样本少、有噪声带来的额外误差。
- RQ1: how does noise change that extra error as I get more data?
  RQ1：数据变多时，噪声怎样影响这部分额外误差？
- RQ2: does a bigger class help or hurt? And does it matter if the target is in the class?
  RQ2：更大的类是有帮助还是有坏处？目标在不在类里有没有关系？
- RQ3: do the answers hold on other concepts and datasets?
  RQ3：换成别的概念和数据集，这些结论还成立吗？
- At the end, I'll also show two extensions.
  最后我还会讲两个扩展实验。

## 3. Datasets: MONK and Car (0:40)

- First, the data. I used two datasets from UCI.
  先说一下数据。我用了 UCI 上的两个数据集。
- MONK has six attributes, a1 to a6, each with two to four values.
  MONK 有六个属性，a1 到 a6，每个属性有二到四个取值。
- Car describes cars, with things like price, doors and safety.
  Car 描述的是汽车，比如价格、车门数和安全性。
- Each file has every combination exactly once. That's 432 points for MONK and 1,728 for Car.
  每个文件都恰好包含所有取值组合各一次：MONK 有 432 个点，Car 有 1,728 个。
- So I can put a uniform distribution on them and compute the risk exactly.
  所以我可以在上面取均匀分布，把风险精确算出来。
- I only use the inputs, though. The labels come from target concepts I picked.
  不过我只用了输入部分。标签来自我选定的目标概念。
- One of them, M-complex, is the real MONK-1 concept. In E1, I also try Car's real labels.
  其中 M-complex 就是真实的 MONK-1 概念。在 E1 里我也试了 Car 的真实标签。

## 4. Setting: exact empirical risk minimization and the noise formula (1:00)

- Now the setting. My learner is exact empirical risk minimization. It just tries every rule in a small class and keeps the one with the lowest training error.
  接下来是实验设定。我的学习算法是精确的经验风险最小化：把小类里的每条规则都试一遍，留下训练误差最低的那条。
- So the search itself never fails. If there's an error, it comes from the class, the sample, or the noise.
  所以搜索本身不会出错。如果有误差，只会来自类、样本或者噪声。
- H1 has constant rules and single tests, like "a5 equals 1". H2 also allows two tests joined by AND.
  H1 包含常数规则和单个条件，比如“a5 等于 1”。H2 还允许用 AND 连接两个条件。
- On MONK, that's 19 rules versus 138. On Car, it's 23 versus 206.
  在 MONK 上是 19 条规则对 138 条，在 Car 上是 23 条对 206 条。
- For noise, each label flips with probability p.
  噪声方面，每个标签以概率 p 被翻转。
- The key formula is at the top. Noisy risk equals p plus (1 minus 2p) times clean risk.
  最上面是关键公式：带噪声风险等于 p 加上 (1−2p) 乘以干净风险。
- So noise doesn't change which rule is best. It just shrinks the gaps between rules.
  所以噪声不会改变哪条规则最好，它只是把规则之间的差距缩小了。
- With a small sample, the best rule gets harder to spot.
  样本少的时候，最好的规则就更难被找出来。

## 5. Six-task design (0:55)

- Here are my six tasks, three on MONK and three on Car.
  这是我的六个任务，MONK 和 Car 各三个。
- The simple tasks are controls. Both classes contain the target.
  simple 任务是对照组，两个类都包含目标。
- The conjunction tasks have an AND target, so only H2 can represent it. So they test if a richer class helps.
  conjunction 任务的目标是一个 AND 规则，只有 H2 能表示。它们检验更强的类到底有没有用。
- In the complex tasks, both classes have the same best risk. So any difference comes from class size.
  complex 任务里两个类的最优风险一样，所以有差别就只能来自类的大小。
- I tried four sample sizes and five noise rates, with 20 repeats each. That's 4,800 runs of empirical risk minimization.
  我试了四种样本量和五种噪声率，每种重复 20 次，一共运行了 4,800 次经验风险最小化。
- H1 and H2 always see the same data, so I can compare them pair by pair.
  H1 和 H2 每次看到的数据都一样，所以可以一对一比较。
- I also wrote 96 tests for the code.
  我还写了 96 个自动测试来检查代码。

## 6. Result 1 (RQ1): noise and sample size (1:05)

- Okay, first result: noise and sample size. Each small plot is one task.
  好，第一个结果：噪声和样本量。每个小图是一个任务。
- Sample size goes along the x-axis, and clean excess risk goes up the y-axis.
  横轴是样本量，纵轴是干净的超额风险。
- Excess risk is just how much worse my rule is than the best rule in the class.
  超额风险就是我学到的规则比类里最好的规则差多少。
- The bars on the right are averages. Top bars first.
  右边的条形图是所有结果的平均。先看上面的条。
- Up to 10 percent noise, they're tiny, only 0.002 to 0.004. At 20 percent we get 0.015, and at 30 percent it jumps to 0.052.
  噪声在 10% 以内时，条非常短，只有 0.002 到 0.004。到 20% 是 0.015，到 30% 一下跳到 0.052。
- The bottom bars go the other way. With 50 samples the excess is 0.040, but with 400 it's down to 0.001.
  下面的条正好反过来。50 个样本时超额风险是 0.040，400 个时降到 0.001。
- So more data takes care of most of the noise.
  所以更多的数据能解决大部分噪声的影响。
- This matches the formula. At p = 0.1 the gaps keep 80 percent of their size, but at 0.3 only 40 percent.
  这和公式是一致的：p = 0.1 时差距还剩 80%，p = 0.3 时只剩 40%。

## 7. Result 2 (RQ2): representation vs. estimation (1:00)

- The second result is about the class. In each panel, the dotted line is the best risk the class can reach. I'll call it R-star.
  第二个结果是关于假设类的。每个小图里，虚线是这个类能达到的最好风险，我记作 R*。
- Everything above that line is excess risk.
  虚线上面的部分都是超额风险。
- On both conjunction tasks, H2 beats H1 in every setting. The average gap is 0.065 to 0.260.
  在两个 conjunction 任务上，H2 在所有设置下都比 H1 好，平均差距在 0.065 到 0.260 之间。
- The most interesting case is in the table: M-conj with 100 samples and 30 percent noise.
  最有意思的是表里这个情况：M-conj，100 个样本，30% 噪声。
- Here H2 actually has the bigger excess, 0.172 versus 0.050. So yes, it overfits more.
  这里 H2 的超额风险反而更大，0.172 对 0.050，也就是说它确实过拟合更多。
- But its total risk is still lower, 0.172 versus 0.300. That's because H1 is stuck at 0.25 and can never do better.
  但它的总风险还是更低，0.172 对 0.300。因为 H1 卡在 0.25，永远不可能更好。
- So "the bigger class overfits more" and "the bigger class is better" are both true. You only see that once you split the error.
  所以“大的类过拟合更多”和“大的类更好”是同时成立的。只有把误差拆开才看得出来。

## 8. Result 3 (RQ3): generality, H3 and real Car labels (1:10)

- Third, do these patterns hold more generally? Mostly yes.
  第三，这些规律更普遍地成立吗？基本上是的。
- The jump at 30 percent noise shows up on both MONK and Car. So do the drop with more data and H2's advantage.
  30% 噪声时的跳升在 MONK 和 Car 上都有，数据变多时的下降和 H2 的优势也都有。
- One thing did surprise me. On the complex tasks, I expected the bigger class to pay a price, and it didn't.
  有一点让我挺意外：在 complex 任务上，我以为大的类会付出代价，结果并没有。
- Turns out H2 almost always picks a single test, so it barely uses its extra rules.
  原来 H2 几乎总是选单个条件，基本没用到多出来的规则。
- To double-check, I added an even bigger class, H3, with three-test rules. On the same samples, it picked the same rule as H2 in 99 percent of trials.
  为了再确认一下，我又加了一个更大的类 H3，包含三个条件的规则。在同样的样本上，它有 99% 的情况和 H2 选了同一条规则。
- I also tried Car's real labels, in this figure. This one wasn't planned, so I treat it as extra evidence.
  我还试了 Car 的真实标签，就是这张图。这个实验不是事先计划好的，所以我只把它当作补充证据。
- Here neither class is perfect: the best risk is 0.287 for H1 and 0.230 for H2.
  这里两个类都不完美：H1 的最优风险是 0.287，H2 是 0.230。
- This is the only place where the bigger class really pays, about 0.02 to 0.03 more excess at 30 percent noise.
  只有这里大的类真的付出了代价：30% 噪声时，超额风险多了大约 0.02 到 0.03。
- But H2 still has lower total risk in all 20 settings.
  但 H2 的总风险在全部 20 个设置里还是更低。

## 9. Extension E5: class-conditional noise (1:00)

- One more extension. So far the noise was symmetric: both labels flip at the same rate.
  再讲一个扩展实验。前面的噪声都是对称的，也就是两种标签翻转的概率一样。
- Here, positives and negatives flip at different rates. Then the noisy risk turns into a weighted sum of false negatives and false positives.
  这里正负标签的翻转概率不同，带噪声的风险就变成了假阴性和假阳性的加权和。
- If the target is realizable, the best rule makes neither mistake, so it still wins.
  如果目标是可实现的，最好的规则两种错误都不犯，所以它还是赢家。
- But if the target is agnostic, some other rule can win instead.
  但如果目标是不可知的，就可能换成别的规则胜出。
- Look at the table. Here negatives flip 40 percent of the time.
  看这张表，这里负标签有 40% 的概率被翻转。
- On both complex tasks, empirical risk minimization ends up just predicting 1 everywhere. The excess is 0.25 and 0.22, and more data doesn't fix it.
  在两个 complex 任务上，经验风险最小化最后干脆全部预测 1，超额风险是 0.25 和 0.22，而且数据再多也没用。
- With symmetric noise at the same average rate, the excess is zero.
  换成同样平均噪声率的对称噪声，超额风险是 0。
- So under asymmetric noise, whether the target is realizable really matters.
  所以在非对称噪声下，目标是否可实现影响非常大。

## 10. Extension E6: exact search vs. greedy CART (1:00)

- The last extension compares exact search with CART, the usual greedy tree learner, on the same samples.
  最后一个扩展实验比较精确搜索和 CART，也就是常用的贪心决策树，用的是相同的样本。
- First, depth-2 CART. Exact search over depth-2 trees always finds the lowest training error.
  先看深度 2 的 CART。在深度 2 的树里做精确搜索，总能找到最低的训练误差。
- The top bars show how often CART missed it: 17 percent with no noise, and 67 percent at 30 percent noise. On M-complex, it missed almost every time.
  上面的条是 CART 没找到的比例：没有噪声时 17%，30% 噪声时 67%。在 M-complex 上它几乎每次都没找到。
- Then the full tree, the dotted gray line. It fits the training data almost perfectly, so it learns the noise too.
  再看完全生长的树，就是灰色点线。它几乎完美拟合训练数据，所以把噪声也学进去了。
- In the bottom bars, at 400 samples and 30 percent noise, its clean risk is 0.305. By then it has 171 leaves on average.
  下面的条：400 个样本、30% 噪声时，它的干净风险是 0.305，这时平均有 171 个叶子。
- The depth-2 learners stay around 0.06.
  深度 2 的方法都在 0.06 左右。
- So a greedy learner brings its own error, and that's why I stuck with exact empirical risk minimization.
  所以贪心算法会带来它自己的误差，这也是我坚持用精确的经验风险最小化的原因。

## 11. Conclusions 1/2: what the experiments answer (0:45)

- So, to wrap up. RQ1: noise only really hurts at high rates. Up to 10 percent, you barely notice it.
  最后总结一下。RQ1：噪声只有在噪声率高的时候才真正有影响，10% 以内几乎察觉不到。
- More data fixes most of it, because noise shrinks the gaps but doesn't change the best rule.
  更多的数据能解决大部分问题，因为噪声只是缩小差距，不会改变最好的规则。
- RQ2: what decides is each class's floor. On the conjunction tasks, H2 always wins. On the complex tasks, there's no difference.
  RQ2：起决定作用的是每个类的下限。conjunction 任务上 H2 每次都赢，complex 任务上没有差别。
- RQ3: the trends hold on MONK, on Car, and on Car's real labels.
  RQ3：这些规律在 MONK、Car 和 Car 的真实标签上都成立。
- The one exception is asymmetric noise. There, agnostic targets get biased, but realizable ones don't.
  唯一的例外是非对称噪声：不可知目标会产生偏差，可实现目标不会。

## 12. Conclusions 2/2: what it means (0:45)

- So what does it mean? First, the bound. No run ever broke it, but it's really loose, because it only counts the class size.
  那这些结果说明了什么？第一，理论界。没有一次超出它，但它非常松，因为它只看类的大小。
- In 7 of 80 settings it's above 1, so there it doesn't tell us anything.
  80 个设置里有 7 个的界大于 1，在那些地方它什么也说明不了。
- Second, class size alone isn't the cost. A bigger class only paid extra when it actually used its extra rules.
  第二，类的大小本身不是代价。大的类只有真正用上多出来的规则时，才会多付出误差。
- Third, exact search matters, since greedy CART adds its own error.
  第三，精确搜索很重要，因为贪心的 CART 会带来自己的误差。
- Limitations: most of my concepts are designed, the classes are small, and I only have 20 repeats.
  局限性方面：大部分概念是我设计的，类比较小，而且只重复了 20 次。
- My main takeaway: if a model does badly on noisy data, don't just blame the noise. Check what the class can represent first.
  我最主要的收获是：模型在噪声数据上表现不好时，别只怪噪声，先看看这个类能表示什么。

## 13. Thank you / Q&A (Q&A)

- Thanks for listening! I'm happy to take any questions.
  谢谢大家的聆听！欢迎提问。
