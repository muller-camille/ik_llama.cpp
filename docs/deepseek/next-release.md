since: rhel8-b5412

**The scripts run on a machine with one socket.**

- `deepseek.sh` and `charger-deepseek.sh` loaded the weights twice, one copy per socket, and failed on a machine with a single memory node. They now load them once there. `COPIES=1` does the same on a machine with two sockets, to save 277 GiB.
- With this model one copy is 277 GiB of weights, the engram table of 189 GiB (loaded once in every case) and the drafter: about 475 GiB before the server's own memory.
- Before loading, `deepseek.sh` counts what is left to load and compares it with the memory that is available: it stops, with nothing loaded, when less than `RESERVE` GiB (16 by default) would be left for the server and the system. `FORCER=1` loads anyway.
- `profil.sh`, `mesure.sh`, `drafter.sh` and `reprises.sh` give the server the copy for the other socket only when it is there.
- Nothing changes on a machine with two sockets, and nothing in the binaries. Not tried on a one-socket machine: the scripts are checked for syntax only.
