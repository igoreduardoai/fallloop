# Security Policy

FallLoop is research software. **It is not a medical device** and must not be used to monitor real people or to make care decisions. The AWS deployment serves a dashboard through a public Lambda Function URL, so reports about that deployment are welcome too.

## Supported versions

| Version | Security maintenance |
| --- | --- |
| Latest commit on the default branch | Reports reviewed; fixes target that branch |
| Older commits and tags | No guaranteed backports; reports still welcome |

## Report a vulnerability privately

**Do not disclose vulnerability details in a public issue, discussion or pull request.**

Use the repository's **Security** tab and **Report a vulnerability** (GitHub private vulnerability reporting),
if it is available for this repository. If it is not available, open a public issue that only asks the maintainer
([@igoreduardoai](https://github.com/igoreduardoai)) for a private contact channel, with the subject
`FallLoop security report`, and include no details. The maintainer will arrange a private channel.

Once a private channel is established, useful information includes:

- affected commit, component and dependency versions;
- expected behavior, observed behavior and potential impact;
- minimal reproduction steps using synthetic data;
- operating system and runtime versions;
- whether you want public credit.

Do not attach credentials, personal data, real patient or billing records, or confidential datasets.
A working exploit is not required to report a concern.

## Response

This is a small research project without a staffed incident-response service. The maintainer aims to acknowledge
reports within 5 business days and to give an initial assessment within 14 calendar days. These are targets, not
guarantees. No paid bug bounty is offered.

## Responsible testing

Use systems and data you own or have explicit permission to test, and the minimum non-destructive steps needed.
Do not access other people's data, use social engineering, or degrade third-party services. The maintainer cannot
authorize testing against GitHub, model providers, cloud providers or other third-party infrastructure.
