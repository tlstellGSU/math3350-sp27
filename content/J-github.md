---
title: "Git and GitHub"
---

::: {.callout .objectives title="After this appendix you can"}
- Explain what a repository, a commit, a branch and a pull request are.
- Create a private repository, invite collaborators, and upload and edit files, all in a web browser.
- Propose a change on a branch, review a partner's change, and merge it.
- Resolve a merge conflict.
- Use Git from the terminal and from VS Code when you are ready.
:::

Scientific code changes for months, and usually several people change it. **Git** records every version of a folder, so nothing is ever lost and every change has an author and a reason. **GitHub** is a website that stores Git repositories online and adds tools for teams: invitations, reviews, and a history you can browse. [Assignment 0](assignment-0.html#part-b) walks through all of this with a partner. Your project team will use it for its code and report.

## Five ideas {#ideas}

| Idea | What it means |
|:---|:---|
| **Repository** (repo) | a project folder whose whole history Git keeps |
| **Commit** | a saved snapshot of the repository, with a message saying what changed and why |
| **Branch** | a separate line of commits, for working on a change without disturbing `main` |
| **Pull request** (PR) | a request to merge one branch into another, with a place to discuss and review it |
| **Merge** | combining the commits of two branches; a **conflict** arises when both changed the same lines |

![Two branches. Commits on `main` (blue) are the shared version. A teammate starts the branch `add-function` (orange), commits twice, and opens a pull request. After review it is merged, and `main` contains both lines of work.](fig:git-branches)

The habit that makes Git useful is to **commit small, related changes often, with messages that say why**. "Fix sign error in the SIR recovery term" helps your team a month later. "update" does not.

## An account {#account}

Create a free account at [github.com](https://github.com). The username is public, so it need not show your real name. Use a password that you use nowhere else, and turn on two-factor authentication when GitHub asks. As a student you can also apply for the free **GitHub Student Developer Pack**, but this course does not need it.

## A private repository {#repository}

1. Click **+** at the top right of any GitHub page, then **New repository**.
2. Name it, for example `math3350`. Names use letters, digits, `-`, `_` and `.`.
3. Choose **Private**.
4. Tick the option to add a **README** file, so the repository is not empty.
5. Click **Create repository**.

The README is the front page of the repository, written in Markdown: `#` for headings, `*` for lists, and `$...$` for math, as on this website. For the project, say there what the code does and how to run it.

## Collaborators {#collaborators}

Only people you invite can see a private repository. To invite someone:

1. Open the repository, and click **Settings**.
2. In the sidebar, under **Access**, click **Collaborators**.
3. Click **Add people**, search for the username, and confirm.

The person receives an invitation by email, and has access once they accept. Collaborators can read the repository, push commits, and open and merge pull requests.

## Adding and editing files in the browser {#upload}

- **Upload files.** On the repository's main page, choose **Add file → Upload files**, drag in the files (for example a notebook downloaded from Colab), write a commit message, and click **Commit changes**. Uploading a file with an existing name replaces it, and the old version stays in the history.
- **Create a file.** **Add file → Create new file**. Type a name such as `.gitignore` or `src/tools.py` (the `/` makes a folder).
- **Edit a file.** Open it and click the pencil icon. When you commit, GitHub asks whether to commit to `main` or to **create a new branch** for this commit and start a pull request.
- **History.** Click **Commits** (or the clock icon) to see every version, who made it and why. Any old version of a file can be viewed or restored.

GitHub shows notebooks with their output, so teammates can read your results without running anything.

## Branches and pull requests {#pull-request}

On a team, nobody commits straight to `main`. Instead:

1. **Make a branch.** Click the branch menu (it shows `main`), type a new name such as `add-function`, and choose **Create branch**. Or let GitHub create one when you commit an edit.
2. **Commit to the branch.** Make your changes, choosing that branch when you commit.
3. **Open a pull request.** A yellow banner offers **Compare & pull request**. Check that the **base** is `main` and the **compare** branch is yours. Give a title and a description: what changed, why, and how you checked it. Click **Create pull request**.
4. **Review.** A teammate opens the **Files changed** tab, clicks the **+** beside a line to comment on it, and finishes with **Review changes**: a comment, an approval, or a request for changes.
5. **Merge.** When the review is done, click **Merge pull request**, then delete the branch.

A good review in this course asks the questions of the verification checklist: does the code run, is there a test, does the result agree with a case known by hand ([Appendix B.7](H-debugging.html#silent))? Reviewing is also the cheapest way to learn from your teammates.

## Merge conflicts {#conflicts}

If two branches change the same lines, Git cannot know which version to keep, and the second pull request reports a **conflict**. On GitHub:

1. In the pull request, click **Resolve conflicts**.
2. The editor shows both versions between markers:

   ```text
   <<<<<<< add-intro
   We model the spread of influenza in a boarding school.
   =======
   We fit the SIR model to data from a 1978 outbreak.
   >>>>>>> main
   ```

3. Edit the text into the version you want, for example by combining both sentences, and **delete all three marker lines**.
4. Click **Mark as resolved**, then **Commit merge**. The pull request can now be merged.

Conflicts are normal, not errors. They are rarest when everyone pulls the latest `main` before starting, keeps branches short-lived, and splits work by file.

**Notebooks conflict badly.** A notebook file stores code, output and metadata as one large text file, so two people editing one notebook almost always conflict, and the conflict is hard to read. For team projects, put shared functions in `.py` files, which merge cleanly, and give each person their own notebook that imports them ([Appendix B.5](G-coding.html#reproducible)).

## What not to commit {#ignore}

A file named `.gitignore` lists files that Git should skip:

```text
.venv/
__pycache__/
.ipynb_checkpoints/
*.zip
```

Never commit passwords, API keys, your GSU credentials, other students' information, or data you are not allowed to share. Deleting such a file later does not remove it from the history. Keep large data files (more than a few megabytes) out of the repository too; put them in a shared Drive folder and say in the README where to get them.

## Git on your own computer {#local}

When you work in VS Code ([Appendix B.2](F-vscode.html)), it is faster to use Git directly. Install Git from [git-scm.com](https://git-scm.com/downloads), then tell it who you are, once:

```text
> git config --global user.name "Your Name or Username"
> git config --global user.email "the email address of your GitHub account"
```

The daily commands ([Appendix B.1](E-terminal.html#git) introduces the terminal):

| Command | Does |
|:---|:---|
| `git clone URL` | copy a repository from GitHub to your computer, once |
| `git pull` | get your teammates' latest commits; do this first, every session |
| `git switch -c add-function` | create a branch and move to it |
| `git status` | what has changed, and what is staged |
| `git add file.py` | stage a change for the next commit |
| `git commit -m "message"` | record the staged changes |
| `git push` | send your commits to GitHub (the first push of a new branch needs `git push -u origin add-function`) |
| `git log --oneline` | the history, one line per commit |

The first time you push, GitHub asks you to sign in through the browser. VS Code does the same steps from its **Source Control** panel (the branching icon in the left bar): stage with **+**, type a message, click **Commit**, then **Sync Changes**. Conflicts open in a merge editor with buttons to accept one side, the other, or both.

[GitHub Desktop](https://desktop.github.com) is another choice, with buttons instead of commands.

## Pair programming with Live Share {#live-share}

The **Live Share** extension for VS Code (by Microsoft) lets a partner join your VS Code session from their own computer. Both of you see and edit the same files, follow each other's cursor, and can share a terminal. It suits pair programming and debugging together, in person or remotely. Install it from the Extensions view, click **Live Share** in the status bar, and send the link. Only share sessions with people you trust, since a shared terminal runs commands on your computer.

Live Share is for working *at the same time*. GitHub is still where the finished work goes.

## A workflow for the project {#workflow}

1. One teammate creates the team repository, private, with a README and a `.gitignore`, and invites the others and the instructor.
2. Agree on a folder layout, such as the one in [Appendix B.5](G-coding.html#reproducible).
3. Each piece of work gets its own branch and pull request. Another teammate reviews it before it is merged.
4. Shared functions live in `.py` files with tests; notebooks import them.
5. Pull before you start, and push at the end of every session, so nobody's work exists only on one laptop.

The commit history also shows each person's contribution. It is part of the team's record of work for the individual contribution rule ([project instructions](project.html)).

## Practice {#practice}

**1.** You and a partner both edit `README.md` on separate branches: you change line 1, your partner changes line 5. Will merging both cause a conflict?

<details><summary>Answer</summary>

No. Git merges changes to different lines automatically. A conflict needs changes to the same lines, or to lines right next to each other.
</details>

**2.** A teammate committed `api_key.txt` and then deleted it in the next commit. Is the key safe?

<details><summary>Answer</summary>

No. The file is still in the history, and anyone with access can open the earlier commit. Treat the key as exposed: cancel it and make a new one. Then add the file name to `.gitignore`.
</details>

**3.** Why is it better for a team to keep shared functions in `.py` files than in one shared notebook?

<details><summary>Answer</summary>

A `.py` file is plain text, so Git can merge changes from different people line by line, and reviews show exactly what changed. A notebook also stores outputs and metadata, so almost any two edits conflict, and the differences are hard to read.
</details>
