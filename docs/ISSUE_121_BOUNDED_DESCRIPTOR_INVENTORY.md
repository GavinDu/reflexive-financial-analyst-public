# Epic #2 atomic #121 — bounded, descriptor-safe local research artifact inventory

## Principal quant/security failure mode

The original `freeze_inventory` used `Path.read_bytes()` after checking paths for symlinks, so a caller-controlled path could be replaced between checking and reopening it (a file or directory symlink race), or point to an arbitrarily large file and exhaust a research worker's memory. An unusual FIFO/special source could block indefinitely, and the `verify_inventory` path could accept unbounded forged entry count/length without early rejection. These are local research replay integrity and operational safety gaps even though this code cannot submit a broker order.

## Scoped Python 3.12 implementation

Inventory is capped at 256 named files, 512 UTF-8 bytes per normalized relative path, 64 MiB per regular file and 512 MiB total. Each path is checked before opening against traversal, nonprintable components, duplicates and slash ambiguity. A no-follow `os.open` root descriptor and `dir_fd` traversal open nested directories and files, preventing symbolic-link replacement from being followed after validation. Final files open with `O_NONBLOCK|O_NOFOLLOW`; `fstat` requires a regular file and preflight byte limit. A streaming SHA256 over <=1 MiB chunks preserves the exact prior receipt/hash contract, while pre/post file inode/length/mtime/ctime checks reject ordinary concurrent mutations. Manifest verification validates type/size/bounds and exact fields before it replays the same bounded source reads. The resulting manifest schema and hash of small unchanged legitimate files remain byte-identical to the previous implementation.

Adversarial direct tests cover sparse oversized files without read, FIFO nonblocking rejection, nested symlink directories, file symlink replacement **between name validation and open**, corrupted file during descriptor read, source mismatch, forged receipt types/sizes, too many files and exact historical SHA parity. Full Python 3.12 core tests and pinned actual NautilusTrader/vectorbt model regression jobs required before closure.

## Scope and principal quant challenger limits

Open file descriptors protect against pathname/symlink substitution and bound memory in normal execution, but they do not prove a provider's originally published time, signature, data license, venue calendar, trustworthy file-system clock or final source consumption in every downstream feature. An attacker able to replace source bytes *before the manifest was first computed* can still create a syntactically valid local hash. Source first-known external receipts #25, original broker/custodian cash/fills #26, signed human go/no-go #27, actual source-consumption replay #18, and whole Epic #2 remain OPEN. This adds no broker SDK access or risk-increasing paper/live permission.
