# Internship submission guide

## Local review

Read the executive summary and research paper under `docs/`. Replace the author placeholder with your confirmed name and regenerate or update the final files before submitting. Review the aggregate demo locally and verify the figures match the workbook. The explanation storyboard and feedback outline are ready under `docs/`.

## GitHub

The source repository runs directly from the committed aggregate snapshot in `demo/`. Use the `main` branch for release and keep the source workbook, private records, and fitted course-level models in their ignored local locations.

```bash
git diff --cached --name-only
git push -u origin main
```

Review derived aggregate changes before future updates. The standalone export script remains available for local release review.

## Streamlit Community Cloud

Sign in and connect the authorized GitHub account. Choose **Create app**, select the repository and branch, set the file path to `app.py` and choose Python 3.12 under advanced settings. The aggregate build has no required secrets. Verify the overview, revenue chart, simulator and CSV downloads in a fresh browser session. Copy the HTTPS link produced after successful deployment. [Streamlit deployment documentation](https://docs.streamlit.io/deploy/streamlit-community-cloud/deploy-your-app/deploy)

## Reports and videos

Upload the final research PDF to an approved sharing service and configure the intended viewer access. Use the project narration and screen cues to record a four-to-six-minute project video. Read the separate two-to-three-minute feedback outline and replace its prompts with first-hand experience before recording. Upload both videos with the required visibility settings and collect their HTTPS links. Use aggregate screens for public videos when the dataset owner has cleared the aggregate release.

## Final portal checklist

- [ ] GitHub repository URL · use the verified release repository link
- [ ] Research paper URL · local PDF ready, sharing permission and hosting pending
- [ ] Deployed project URL · local build verified, cloud authorization pending
- [ ] Explanation video URL · script ready, recording and upload pending
- [ ] Feedback video URL · personal details, recording and upload pending
- [ ] Verify all five links in an incognito window with the intended access level
