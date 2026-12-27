# AM1 radical pins

Built unmodified [OpenMOPAC 23.2.5](https://github.com/openmopac/mopac/tree/052691223d19935a89f0fe18cd12301bd83e4201)
from the commit tarball on Linux with GNU Fortran 13.3, CMake Release,
TESTS=OFF, target mopac. SHA256 digests follow.

- Source archive 275c466b266e731b316b8140406390ed89fcde7d4a0149dbea0d9a47d8d78cd4
- mopac 5cec8271b3bde380ec1e699daaccacf0919f073ced8c4ee39aaa2374d7f5dab3
- libmopac.so ce9100814f958ef103cbcfbd64e64e6a53fb6ba42cafc23cd0451f0d3f2588e4

The aminoperoxy deck used a second Release build from the same verified
source archive. It reproduced all four earlier pins exactly.

- mopac 4037d110f52be25fee7656296dbdd4ee6404acbe7c450db99fd891ffafd218dc
- libmopac.so 5fd39d2c46f986bb3f0ccc18d0f04779d6fbd4f97f39494c03a4a71b7acd2e22

Follow the [live archive replay](../live-23.2.5/README.md) with this directory
and binary. Copy the resulting AUX and OUT files to outputs/ as *.aux.txt
and *.out.txt before extraction. Two independent cold runs produced identical
pins. All 666 displaced calculations kept their spin. The largest absolute
difference between the native gradient and the refined heat derivative was
8.90e-7 eV/Å or less.
