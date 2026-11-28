# Security

## Reporting a problem

Please do not open a public issue for a security problem.

Report it privately through GitHub: on this repository's **Security** tab, choose **Report a vulnerability**. Say what the problem is, how to reproduce it and which version you used. We will confirm that we received the report and keep you informed while we work on a fix.

## What is in scope

- The code in this repository.
- The way it loads released weights.

## Loading weights safely

Released weights are stored as `safetensors` files, which hold numbers only. Loading them with this package never runs code from the file.

Only load weights from a source you trust. A file from an unknown source can still hold a model that gives misleading answers, even though loading it cannot run code.
