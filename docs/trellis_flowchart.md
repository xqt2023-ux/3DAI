# TRELLIS Inference and Training Flow

The following flowchart summarizes how user inputs move through the TRELLIS system during inference and how training data is processed. The diagram focuses on the shared components orchestrated by the pipelines, datasets, and trainers.

```mermaid
flowchart TD
    subgraph Load[Model Loading]
        A[pipeline.json config]
        A --> B[Pipeline.from_pretrained]
        B --> C[trellis.models.from_pretrained]
        C --> D[Assemble sub-models & samplers]
    end

    subgraph Infer[Inference Pipelines]
        direction TB
        D --> E{Pipeline type}
        E -->|Image prompt| F[Preprocess image & encode with DINOv2]
        E -->|Text prompt| G[Tokenize & encode with CLIP text model]
        F --> H[Condition dictionary]
        G --> H
        H --> I[Sample sparse structure flow model]
        I --> J[Decode occupancy to sparse coords]
        J --> K[Sample SLAT flow model]
        K --> L[Denormalize structured latent]
        L --> M{Requested outputs}
        M -->|Mesh| N[Mesh decoder]
        M -->|Gaussian| O[Gaussian decoder]
        M -->|Radiance field| P[Radiance field decoder]
        N --> Q[Representations]
        O --> Q
        P --> Q
        Q --> R[Render utilities (multiview/video export)]
        R --> S[3D assets & visualizations]
    end

    subgraph Train[Training & Data Pipeline]
        direction TB
        T[Dataset metadata & latents] --> U[trellis.datasets SLat loader]
        U --> V[Collate sparse tensors & normalization]
        V --> W[Trainer DataLoader]
        W --> X[Training loops (DDP, EMA, logging)]
        X --> Y[Checkpoints & samples]
    end

    D -. provides weights .-> Infer
    D -. provides weights .-> Train
```

