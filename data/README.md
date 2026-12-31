# Graph inputs and model construction

The experiments use two bipartite graphs for regularized budget allocation (RBA) and two undirected graphs for regularized revenue maximization (RRM). The graphs describe observed interactions. Response probabilities, unit prices, and profits are constructed for the models.

## Acquisition

Run the following commands from the repository root.

```bash
python data/download.py
python data/preprocess.py
```

Use `--dataset FilmTrust` on both commands to prepare only FilmTrust. Repeat the flag to select more datasets. Both commands also accept `--data-root PATH`. The runner uses the same option. The default location is `data/`. Downloaded and extracted inputs are excluded from Git.

| Dataset | Data provider | Download name under `raw/` | Input consumed by C++ |
|---|---|---|---|
| FilmTrust | [LibRec ratings](https://github.com/guoguibing/librec/blob/master/librec/demo/Datasets/FilmTrust/ratings.txt) | `filmtrust-ratings.txt` | `raw/filmtrust-ratings.txt` |
| NIPS full papers | [UCI Bag of Words](https://archive.ics.uci.edu/dataset/164/bag+of+words), [KONECT bag-nips](https://konect.cc/networks/bag-nips/) | `docword.nips.txt.gz` or `bag-nips.tar.bz2` | `processed/out.bag-nips` |
| Facebook | [SNAP ego-Facebook](https://snap.stanford.edu/data/ego-Facebook.html) | `facebook_combined.txt.gz` | `processed/facebook_combined.txt` |
| AstroPh | [SNAP ca-AstroPh](https://snap.stanford.edu/data/ca-AstroPh.html) | `ca-AstroPh.txt.gz` | `processed/ca-AstroPh.txt` |

For offline preparation, place the original files under the names above in one directory, then run the following commands with that directory in place of `/path/to/downloads`.

```bash
python data/download.py --from-dir /path/to/downloads
python data/preprocess.py
```

[Source URLs and SHA-256 digests](sources.py) identify the exact inputs. FilmTrust line endings are normalized to LF before hashing. Archive hashes cover compressed bytes. The three extracted files also have independent digests. A mismatch stops processing. The original data remain subject to the providers' terms.

## Transformations

[Preprocessing](preprocess.py) extracts or constructs graph files. The [C++ loaders](../src/applications.cpp) assign coordinate indices, remove redundant edges, build the model, and compute singleton-linked prices. All four datasets have unit target or arc weights before applying the response models.

| Dataset | Input records | Activities | Targets or retained edges |
|---|---:|---:|---:|
| FilmTrust | 35,497 ratings | 1,508 users | 2,071 films, 35,494 distinct pairs |
| NIPS | 1,932,365 word occurrences | 1,500 documents | 12,375 observed words, 746,316 distinct pairs |
| Facebook | 88,234 edges | 4,039 nodes | 88,234 undirected edges |
| AstroPh | 396,160 edge records | 18,772 nodes | 198,050 undirected edges |

**FilmTrust.** For each user–film pair, retain its largest rating. Divide by the maximum observed rating to obtain the per-unit probability. Three duplicate records are removed. See [Guo, Zhang, and Yorke-Smith (2013)](https://ijcai.org/proceedings/2013/386).

**NIPS.** The UCI matrix declares 12,419 vocabulary indices. Relabel the 12,375 indices that occur in the matrix consecutively in order of first appearance, preserving document identifiers, row order, and integer counts. The resulting tab-separated file matches the KONECT edge list byte for byte. The alternative KONECT archive supplies this file directly. Normalize each count by its document length so every document contributes total singleton benefit one.

**Facebook and AstroPh.** Remove self-loops, merge duplicate and reversed edges, and give each remaining edge two directed unit arcs. AstroPh has 60 self-loops. The resulting graphs have 176,468 and 396,100 arcs, respectively. For each arc the activation probability per unit is $1-\exp(-1/10)$. The physical level stays at ten when the feasible capacity varies. See [McAuley and Leskovec (2012)](https://snap.stanford.edu/data/ego-Facebook.html) and [Leskovec, Kleinberg, and Faloutsos (2007)](https://doi.org/10.1145/1217299.1217301).

## Validation

After preprocessing, run `python scripts/verify_solutions.py --root results` to evaluate the published allocations using the graphs. Use `python scripts/verify_solutions.py` for a complete local study in `outputs/`. The [independent evaluator](../scripts/verify_solutions.py) checks the input hashes before reconstructing the models in Python. Use `--dataset FilmTrust` to restrict the check to FilmTrust, or `--data-root PATH` to specify an external input directory. See the [validation criteria](../results/README.md#integrity-checks).

After building the C++ targets and preparing all four inputs, run `./build/verify_experiments data`. The driver checks the graph sizes, transformations, model values, and small-instance algorithm properties. The summaries and figures in this repository can be regenerated without downloading the graphs.
