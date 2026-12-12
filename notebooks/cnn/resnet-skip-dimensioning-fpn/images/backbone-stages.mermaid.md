```mermaid
flowchart LR
    img["Image\n3×224×224"]
    stem["Stem\nConv7 s2 + MaxPool s2\n64×56×56"]
    c2["Stage 1\n64×56×56\n→ C2 stride 4"]
    c3["Stage 2\n128×28×28\n→ C3 stride 8"]
    c4["Stage 3\n256×14×14\n→ C4 stride 16"]
    c5["Stage 4\n512×7×7\n→ C5 stride 32"]
    img --> stem --> c2 -->|"stride 2"| c3 -->|"stride 2"| c4 -->|"stride 2"| c5
```
