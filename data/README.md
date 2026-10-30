# Hamsterster example network

`hamsterster.txt` is ready to use. It is the same prepared file used in the
working project; it has not been regenerated or changed for this copy.

The original network records friendships and family links between users of
Hamsterster. It is an undirected network. This prepared file has:

- 2,426 nodes, numbered from 0 to 2,425;
- 16,630 undirected connections, stored as 33,260 directed edge records;
- no self-loops or duplicate directed records.

Each undirected connection is written twice, once in each direction. The
first line is `# 2426 33260`; every following line is a pair of node numbers,
with the source first and the target second. There are no weights in this
file: the programs assign the initial weights when they run.

Compared with the source edge list, the preparation removes self-loops,
merges repeated undirected connections, renumbers nodes from zero, writes
both directions, sorts the records, and adds the first comment line. No
preparation script or original download is needed to run this copy.

## Source and terms

The data comes from the
[Hamsterster network page at Network Repository](https://networkrepository.com/soc-hamsterster.php).
Credit belongs to Hamsterster and the dataset providers, not to this project.

Network Repository describes its data as Creative Commons
Attribution-ShareAlike in its [data policy](https://networkrepository.com/policy.php).
This prepared copy keeps those terms: credit the source, describe the changes,
and keep the same sharing terms when redistributing it. The policy page does
not name a licence version; this copy does not choose a different version or
apply a software licence to the data.

Please acknowledge Hamsterster and cite:

Ryan A. Rossi and Nesreen K. Ahmed. *The Network Data Repository with
Interactive Graph Analytics and Visualization*. AAAI, 2015.

## File check

The SHA-256 of `hamsterster.txt` is:

```text
2d28ea2dc6f9f018f3344f0684dd7c51f2c57fe997febffd231e97bb9e7ebb3d
```

On Linux, `sha256sum data/hamsterster.txt` prints this value when run from the
folder containing the main README.
