```mermaid
flowchart LR
    x["x\n[B, Cᵢₙ, H, W]"]
    x --> c1["Conv 3×3\nstride s"]
    c1 --> b1["BN + ReLU"]
    b1 --> c2["Conv 3×3\nstride 1"]
    c2 --> b2["BN"]
    b2 --> add["⊕ Add"]
    x -->|"Cᵢₙ=Cₒᵤₜ, s=1"| id["Identity"]
    x -->|"else"| proj["1×1 Conv, stride s\nOption B"]
    id --> add
    proj --> add
    add --> relu["ReLU"]
    relu --> y["y\n[B, Cₒᵤₜ, H/s, W/s]"]
```
