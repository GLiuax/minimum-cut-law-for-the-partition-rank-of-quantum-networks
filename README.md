# A Minimum-Cut Law for the Partition Rank of Quantum Networks

**Ao-Xiang Liu** · Research draft dated 17 December 2026

[Paper and Supplemental Material](mincut_letter.pdf) · [LaTeX source](mincut_letter.tex)

How accurately can a coherent sum of $r$ biseparable vectors approximate a quantum network when each term can choose its own bipartition? For a product of independent, maximally entangled GHZ sources of a common dimension $d$, a single minimum cut attains the optimal squared fidelity at every rank,

$$
F_r(T_H)=\min\{1,r/d^{\lambda(H)}\}.
$$

Here $\lambda(H)$ counts the fewest sources crossing any nontrivial bipartition. Each source may connect any number of laboratories, and parallel sources realize dimensions that are powers of $d$. For a cycle of four Bell pairs, the minimum cut crosses two links. The optimal fidelities at ranks one, two and three are therefore $1/4$, $1/2$ and $3/4$.

## Results

- **Optimal approximation.** Theorem 1 gives both partition rank and border partition rank. The proof implements the [hypergraph splitting theorem of Bérczi and collaborators](https://arxiv.org/abs/2307.08555) by a measurement at one site. The overlap problem and its relation to multipartite entanglement dimension are discussed by [Denker and collaborators](https://arxiv.org/abs/2608.23399).
- **Two measurement settings.** For a connected network with at least one nonsingleton edge that omits a site, Theorem 2 characterizes exactly which pairs of joint pass probabilities are compatible with each rank bound. The settings use the computational and Fourier bases.
- **Many copies.** Theorem 3 treats networks whose configuration is recorded in orthogonal local registers at every site. At fixed fidelity strictly between zero and one, the asymptotic logarithmic rank per copy equals the coherence of formation of the configuration matrix plus the minimum cut of the mean capacities. Sections S6–S8 study a four-party example where exact representation can require exponentially larger rank.

## Reproduction

Run the following commands from the repository root. The PDF builds with TeX Live including REVTeX 4.2, newtx, TikZ and latexmk. Both figures and the supplemental material are included in the source.

```sh
latexmk -pdf -interaction=nonstopmode -halt-on-error mincut_letter.tex
```

The finite checks require Python 3 and NumPy.

```sh
python3 check_partition_networks.py
python3 verify_mincut.py
```

[Network checks](check_partition_networks.py) cover all 2,048 simple hypergraphs on four sites with edges of size at least two. [Fidelity checks](verify_mincut.py) include the measurement bounds, the two-copy rank transitions and 84 numerical optimizations for Fig. 2. Running the second script regenerates [the numerical data](two_copy.csv). The analytic proofs are in the paper.
