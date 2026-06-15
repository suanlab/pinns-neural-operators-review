# Method Families Reference

A compact map of the methods surveyed, grouped by taxonomy quadrant. Citation
keys match [`../data/prisma_core_studies.csv`](../data/prisma_core_studies.csv)
and the paper's bibliography. This is a navigation aid — see the paper for full
discussion.

## Solution-level, physics-informed (Q-I)

### Classical & foundations
| Method | Key idea | Representative work |
|---|---|---|
| PINN | Soft PDE-residual penalty at collocation points | `Raissi2019PINN` |
| Physics-informed ML (overview) | Embedding physical priors in learning | `Karniadakis2021PIML` |
| Deep Galerkin Method (DGM) | Strong-form residual over random samples | `Sirignano2018DGM` |
| Deep Ritz | Variational energy-functional minimization | `Yu2018DeepRitz` |

### Domain decomposition (locality)
| Method | Key idea | Representative work |
|---|---|---|
| XPINN | Space/time subdomains + interface penalties | `Jagtap2020XPINNs` |
| cPINN / dpPINN | Conservative flux matching across subdomains | `Shukla2021ParallelPINNs` |
| FBPINN | Overlapping windows, partition-of-unity blending (no explicit interface loss) | `Moseley2023FBPINN` |
| hp-VPINN | Combines test-space refinement (p) with decomposition (h) | `Kharazmi2021hpVPINN` |

### Weak / variational forms
| Method | Key idea | Representative work |
|---|---|---|
| VPINN | Integral (weak) residual against test functions; lowers derivative order | `Kharazmi2019VPINN` |
| Deep Petrov–Galerkin | Petrov–Galerkin weighted residuals | `Shang2022DeepPetrovGalerkin` |
| Energy/variational PINN | Energy-based physics supervision | `Samaniego2020EnergyPINN` |

### Cross-cutting remedies (apply across quadrants)
| Technique | Targets | Representative work |
|---|---|---|
| Fourier features | Spectral bias | `Tancik2020FourierFeatures` |
| SIREN (sinusoidal activations) | High-frequency representation | `Sitzmann2020SIREN` |
| NTK-aware / self-adaptive loss weighting | Gradient imbalance | `Wang2022NTKPerspective`, `McClenny2023SelfAdaptivePINN` |
| Dual-cone gradient descent | Gradient pathology | `Hwang2024DualConeGD` |
| Residual-based adaptive refinement (RAR) | Sampling sensitivity | `Daw2022SamplingImportance` |
| Hard-constraint encoding | Exact BC/conservation | `Sukumar2022ExactBC` |
| Augmented Lagrangian (ALM) | Constraint satisfaction | `Son2023ALPINNs` |

## Operator-level (Q-II physics-informed / Q-IV data-driven)

| Method | Quadrant | Key idea | Representative work |
|---|:---:|---|---|
| DeepONet | Q-IV | Branch (input function) × trunk (query point); mesh-free | `Lu2021DeepONetNatureMI` |
| FNO | Q-IV | Spectral (Fourier) convolution layers | `Li2021FNO` |
| GNO | Q-IV | Graph kernel integral on unstructured meshes | `Li2020NeuralOperator` |
| GINO | Q-IV | Geometry-informed operator for irregular domains | `Li2023GINO` |
| Transolver / Transolver++ | Q-IV | Transformer attention over general geometries, linear scaling | `Luo2024Transolver` |
| U-NO | Q-IV | U-shaped multiscale operator | `Rahman2023UNO` |
| Spectral Neural Operator | Q-IV | Problem-adapted eigenbases | `Fanaskov2023SpectralNO` |
| LNO | Q-IV | Latent-space operator for large 3D problems | `Wang2024LNO` |
| **PINO** | **Q-II** | Operator loss + PDE residual + BC penalties | `Li2024PINO` |
| PI-DeepONet | Q-II | DeepONet with PDE-residual training | (see paper) |

## Theoretical foundations

| Result | Statement | Work |
|---|---|---|
| Universal operator approximation | Continuous operators are approximable by NN architectures | `ChenChen1995Universal` |
| Neural operator framework | Resolution-independent operators; algebraic rates | `Kovachki2023NeuralOperatorJMLR` |
| FNO universality | Universal approximation bounds for FNO | `Kovachki2021UniversalFNO` |
| DeepONet error estimates | Approximation/error bounds | `Lanthaler2022ErrorDeepONet` |
| Volterra/Wiener series | Classical kernel view of nonlinear operators (neural operators as trainable generalizations) | `Schetzen1980Volterra`, `Boyd1985FadingMemory` |

See also: [Taxonomy](taxonomy.md) · [Training pathologies](training-pathologies.md)
· [Reading guide](reading-guide.md)
