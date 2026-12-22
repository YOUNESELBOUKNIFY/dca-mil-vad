# Video Anomaly Detection with DC Programming

📄 [Documentation (PDF)](https://drive.google.com/file/d/18N_NlkIA21HuNmQC8x-gD7DO0lr3hrhw/view?usp=sharing)

Detect anomalies in surveillance videos (UCF-Crime) using only one label per video.
The MIL ranking loss is written as a difference of convex functions and trained with **DCA**.

![Overview](images/architecture_v2.png)

## Results

| Method | Frame AUC (%) |
|---|---|
| MLP (baseline) | 83.69 |
| Linear + Adagrad | 83.33 |
| **Linear + DCA** | **83.37** |

DCA gives the same accuracy as Adagrad, with no step size to tune.

![Convergence](images/convergence.png)

## Run

    pip install -r requirements.txt
    python telecharger.py
    python experiences.py --data data/ucf