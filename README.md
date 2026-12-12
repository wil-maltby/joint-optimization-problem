# Case Problem: Power Shut-Off Prioritization

<img class="full-width" src="img.jpg" alt="visualize">

I mapped out the plan for a model described below in response to a case study question. I may implement it in code using synthetic data one day but am sharing it now to highlight an interesting optimization problem where two competing factors must be optimized for simultaneously. The original question is paraphrased here.

A power company in a large city has customers who can pay their bills but don't. It wants to shut off power for those who will never pay. It wants to keep power on for customers who are late or forgetful but will eventually pay. Customers who truly can't afford to pay are covered by a donation fund and are out of scope. More customers qualify for shut-off each month than the company can handle. Workers must visit each site in person, and travel time takes up much of their capacity.

Task: Design an analytics framework that recommends which shut-offs to perform each month within the capacity limit. Address these points:
- How to identify which customers should and shouldn't be shut off.
- How to prioritize the customers who should be shut off.
- How to schedule or route shut-offs to cut travel time and complete more of them.
- What data you would need.
- Which models and methods you would use, and how one model's output could feed another.

# Introduction

The problem being addressed is as follows: a power company must shut off power to homes who are past due and never going to pay their bill, but the company has limited resources to do so. The problem can be broken down into three components. First, we must predict which homes we should cut power to. We do not want to shut off power to families who cannot afford to pay or those who simply forgot to pay. Second, we identify the subset of homes that will actually have their power turned off. We cannot simply shut off power to all homes who exceed some probability threshold from step one as there are travel costs and technician wages to consider. Third, an order of homes must be defined in some way so technician routes are optimal.

A core issue arises when breaking this problem down into manageable pieces: they're not independent. In step one, we will know not with complete certainty which homes will or will not ever pay their bills in the future. When we move on to step two, we may simply choose those homes with the highest predicted probability of never paying, but what if they end up being the furthest apart for technicians in the final step? Similarly, if we choose the most efficient route for homes above some predicted probability, we treat the likelihood of being correct as equal for all homes above the threshold. Accuracy is sacrificed in one of the two final steps.

To address this issue, we need a model that handles steps two and three simultaneously. The model will need to use the predicted probability of correctly shutting each home off to decide the specific homes and routes together. An optimization model fits this role. Specifically, the approach can be classified as a spatial stochastic optimization model (I'll refer to it as SSO), spatial because it accounts for distances between homes and stochastic as we will introduce randomness for some of the unknown variables (e.g., gasoline prices).

# Probability Score Model

The first model serves the role of estimating the probability that we should cut power to a home. There are circumstances where we know for a fact that the power should not be cut. For all homes past due on a bill, some effort should be made to contact them. For every home we can remove from the model because we know they need financial assistance or they forgot to pay, our prediction improves because they can immediately be assigned a probability of 0%. Another potential benefit, albeit much less likely, is a financially capable individual that indicates during communication that they will never pay their bill. We can assign them a probability of 100%. The remaining unassigned homes is where our first model comes in.

For this model, I'd try a lasso logistic regression and a tree-based approach like random forest. The following are factors that would be worthy of including as predictors:
- customer's historical billing data
- employment history
- household income
- credit score (if allowed)
- location
- number of dependents
- outstanding balance
- economic indicators: local unemployment rate, local job growth, etc.

I would perform lasso regression to help find viable combinations of factors for the logistic regression corresponding to different levels of T in the constraint inequality. Next, K-fold cross validation would be performed to select from logistic regression models with varying combinations of factors or random forest models with different levels for tuning parameters such as the number of trees and minimum leaf node size. Ultimately, the models are evaluated using ROC-AUC as the raw prediction scores will be used in the subsequent SSO model, not a binary class. The final chosen model would be trained on all training and validation data then evaluated against the test set.

# SSO Model

The purpose of the SSO model will be to provide a solution to minimizing a cost function I'll describe in two parts: travel T and result R.

$$
T=\sum_{k} \sum_{i} \sum_{j} \left(c_m d_{ij} + c_h t_{ij}\right) y_{ijk}
$$

For the total cost of travel T given above, we have $k$ technicians and directed arcs $(i,j)$ connecting each home $i$ to each other home $j$. We have cost per mile $c_m$ and distance $d_{ij}$. We have an analogous product for wages and time. Finally, the $y_{ijk}$ variable is binary, representing the decision for technician $k$ to drive from home $i$ to $j$. In other words, if the tech takes the route, we add the cost, looping over all techs at every home considering a drive to every other home.

$$
R=\sum_{i}p_i(1-x_i)C_{FN} + (1-p_i)x_i C_{FP} - p_i x_i B_{TP}
$$

Next we have R shown above, which is the sum of the net dollar result across all homes. If the home is visited ($x_i=1$), the equation reduces to the following:

$$
\sum_{i}(1-p_i) C_{FP} - p_i B_{TP}
$$

This is equivalent to the expected value of outcomes if the home is shut off, weighted by the certainty established in the earlier model. $p_i$. The false positive cost $C_{FP}$ is losing the future revenue of a customer who was going to pay. Some time value of money calculation must be done to account for the lost future revenue of a paying customer. The same must be done in the positive direction to get the benefit of a true positive $B_{TP}$, a customer you shut off who was never going to pay. I'll rewrite this expected value as $E_i$ for simplicity.

$$
R=\sum_{i}(1-x_i)p_iC_{FN} + x_i ((1-p_i) C_{FP} - p_i B_{TP})
$$

$$
R=\sum_{i}(1-x_i)p_iC_{FN} + x_i E_i
$$

True negatives represent correctly predicting a customer will pay again and doing nothing, which has no associated cost (left out above). It is essentially the baseline for the problem. A false negative here comes into play above when a home is not shut off but it should have been. The power company would do a time value of money calculation to determine lost electricity cost. If the home is not shut off, we assume the cost weighted by the probability that it should have been shut off. Finally, the objective function (cost) can be given simply by the following: 

$$\min C = T + R$$

With this approach, we are able to take into account our level of certainty ($p_i$) and spatial constraints simultaneously to determine the optimal set of homes and order in which to shut them off. Next, we lay out the equations and inequalities to describe the necessary constraints.

For all homes, if the home is selected, it must be assigned exactly one technician. To do this, we have the following equation where 
$z_{ik} \in \{0,1\}$ 
represents whether or not technician $k$ was assigned to home $i$.

$$\sum_k z_{ik} = x_i$$

Similarly, if the home was not selected, all arcs must be set to 0 for it. For all homes $i,j$ and techs $k$, we have

$$y_{ijk} \le z_{ik}, y_{ijk} \le z_{jk}$$

We also must ensure that if a tech $k$ shuts off power at a home $i$, there is exactly one path $y$ that enters home $i$ and exactly one that leaves home $i$. For each technician $k$ and home $i$:

$$\sum_j y_{ijk}=z_{ik}$$
$$\sum_j y_{jik}=z_{ik}$$

The power company will have an office or building that techs originate from at the start of their day. To require this, we include the following constraint so the first path has $i=0$ and the last has $j=0$. In other words, they start and end at the office which will be stored as index $0$. For all technicians $k$, we have

$$\sum_j y_{0jk}=1$$
$$\sum_i y_{i0k}=1$$

For ethical and legal reasons, our techs cannot simply work 24/7. This would certainly be more complicated in reality but let's assume a 12 hour maximum work day for simplicity. We include a variable s to represent average service time that we would get from the company. For all techs $k$ on a given day, we have

$$\sum_i \sum_j t_{ij}y_{ijk} + \sum_i s z_{ik} \le 12 $$

Essentially, we are saying that the total time of all routes taken by the tech plus the total service time of all homes visited cannot exceed the daily limit of twelve.

To complete this model, I had to explore a concept not covered in this class: subtour elimination. I relied on information found on a wikipedia page covering the [travelling salesman problem](https://en.wikipedia.org/wiki/Travelling_salesman_problem). The issue it addresses is a scenario where the optimization model builds a route that satisfies all constraints then, in this case, because there may be more time in the day for the tech to work, an additional route is created. Unfortunately, because our requirement of starting and stopping at the power company office is already satisfied, this additional route could start at any of the homes. In practice, this route would not exist. Below I lay out Miller-Tucker-Zemlin constraints which allow us to prevent this imaginary, disconnected cycle. For all techs $k$,

$$u_{ik}-u_{jk}+1 \le N(1-y_{ijk})$$

$N$ is the number of homes and $u_{ik}$ is an ordering variable that tracks the order in which the homes are visited. If $u_{ik} < u_{jk}$, home $j$ was serviced after home $i$. Put simply, we're saying that if a tech did take the route from $i$ to $j$ ($y_{ijk}=1$), the following must hold

$$u_{ik}+1 \le u_{jk}$$

and for this to be true, we couldn't have visited home $j$ before home $i$ in the past. Additionally, the ordering variable must be between 1 and $N$.

$$1 \le u_{ik} \le N$$

The data required for this model has been discussed to some degree as it was laid out. We covered the costs and benefits of false negatives/positives and true positives. The model assumes the average service time is constant across homes and that we could get an appropriate average from the company.

To better capture uncertainty of certain variables, I will rely on fitted probability distributions. This is the stochastic component of the SSO model. For example, the cost per mile $c_m$ is given by:

$$c_m = (1/mpg) * c_{gallon}$$

We may know the fuel efficiency ($mpg$) of the company's fleet trucks with a high degree of certainty, but energy costs fluctuate quite a bit. I'd fit an appropriate distribution for gasoline prices and generate values from it for the $c_{gallon}$ variable. Similarly, we know the hourly rate of techs from the company, but perhaps there are other models to explore to predict the travel times $t_{ij}$. Taking the time of day into account could help tremendously in avoiding inefficient routes due to traffic. This could easily be its own separate project so I will leave it as a future potential improvement for now.

# Performance

Now that the model has been laid out, a reasonable next step would be to ask the question: does it work? There are a few ways I would go about evaluating performance. 

I would track the results through business KPIs and discussions with techs and customers. If something is violating common sense, it must be addressed. An example would be if a tech mentions that one home took twice as long to service as another. The model must be revised for something like this if it's common.

I would also track the inputs, confirming that the assumed values and probability distributions continue to reflect real life. If the city is growing, traffic congestion may be rising. Any additional model used to measure travel times should account for this. There's a temptation to build a great big model then set it and forget it but unfortunately, the rest of the world keeps changing.

I'd check the output of the model to make sure there are no errors in constraints or how it was specified in general. If our inputs and model specifications are correct, we should be getting optimal routes. Back testing would be performed to see how closely it reflects observed costs and the same testing could be run forward to check how well it continues to align. This would help alert us to any potential inputs or constraints diverging from reality. Some aspects like probability scores would need to be adjusted for testing.
