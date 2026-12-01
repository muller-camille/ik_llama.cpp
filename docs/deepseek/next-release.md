since: rhel8-b5413

**The saved conversations no longer take more memory than a machine has left.**

- `deepseek.sh` always gave the server 100000 MiB for the conversations it sets aside (`-cram`). Without `CACHE_DIR`, or with it on the RAM disk, those are in memory.
- On a machine with one socket and 512 GB, one copy of the model leaves about 25 GiB: 100000 MiB of conversations would have had the server killed by Linux.
- `CACHE_RAM` (MiB) now sets that size. When the conversations are kept in memory and `CACHE_RAM` is not set, the script lowers it to half of what is available after loading, less `RESERVE`, and says so. The other half is for the server, whose memory on such a machine is not measured.
- Computed from the sizes of the model, not measured: unchanged (100000 MiB) on the 2-socket server, about 3900 MiB on a 1-socket machine of 500 GiB.
- `CACHE_DIR` can also be a folder on a local disk (not the NFS): the conversations then take no memory, and the limit stays at 100000 MiB. Not tried yet.
- Nothing changes in the binaries. The script is checked for syntax only.
