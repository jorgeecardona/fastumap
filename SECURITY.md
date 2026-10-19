# Security Policy

## Supported versions

`fastumap` is pre-1.0. Only the latest release on PyPI is supported. Fixes land on `main`
and ship in the next automatic release; there are no backports.

## Reporting a vulnerability

Please do not open a public issue for a security problem.

Email **jorgeecardona@gmail.com** with a description, the affected version, and steps to
reproduce. You can expect an acknowledgement within a few days. Once a fix is released, the
report will be credited unless you ask otherwise.

## Scope

`fastumap` reduces and clusters numeric arrays with NumPy, SciPy, and a precompiled Rust kernel
(`fastumap._accel`). It executes no code from its inputs; the surface to consider is malformed
array input reaching the native kernel.
