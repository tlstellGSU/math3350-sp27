---
title: "Google Colab"
---

::: {.callout .objectives title="After this appendix you can"}
- Open Google Colab, and run a course notebook in it.
- Start a notebook of your own for an assignment.
- Save your work to Google Drive, download it as a notebook, and submit it.
- Use data files, install packages and keep a Colab session working.
- Open notebooks from GitHub, and share a notebook with your team.
:::

**Google Colab** runs Jupyter notebooks on Google's computers, in your browser. It is free, needs no installation, and has NumPy, SciPy, Matplotlib and pandas already installed. You can do every assignment in Colab, from any computer, including a Chromebook or a library computer. [Appendix B.2](F-vscode.html#where) compares it with the other ways to run code.

## Getting started {#start}

1. You need a Google account. A personal Gmail account works. If you prefer, make a new account just for coursework.
2. Go to [colab.research.google.com](https://colab.research.google.com) and sign in.
3. A window offers recent notebooks and examples. Close it, or choose **New notebook** to try a blank one.

A notebook is a list of **cells**. A code cell runs Python; a text cell holds notes, and can use the same math notation as this website, between dollar signs.

| Action | How |
|:---|:---|
| Run the current cell | Shift+Enter (runs and moves to the next), or the ▶ button |
| Run everything | **Runtime → Run all** |
| Add a code cell or text cell | **+ Code** or **+ Text** at the top |
| Start again with nothing in memory | **Runtime → Restart session** |
| Stop a cell that runs too long | the ■ button on the cell, or **Runtime → Interrupt execution** |

Try it: in a code cell, type `import numpy as np; print(np.pi)` and press Shift+Enter. The first run takes a few seconds while Colab connects to a computer, called the **runtime**. The status at the top right shows **Connected**, with RAM and disk bars, when it is ready.

## Opening a course notebook {#open}

Each chapter page on this site has a **Download notebook** button. The chapter notebook holds the chapter's text and examples, for reading and experimenting. Then, in Colab:

1. **File → Upload notebook**, and choose the downloaded `.ipynb` file.
2. **Runtime → Run all** to run the examples, or run cells one by one as you read.
3. Change the examples and rerun them as much as you like. Your copy is yours.

Assignments are **not** done in the chapter notebook. Each assignment gets a new notebook of your own, described next.

## Your own assignment notebook {#own-notebook}

For every assignment, start a new, empty notebook. Writing your own notebook from the start is how you will work on the project and after the course, and it keeps your submission short: only your work, not the chapter.

1. **Create it.** In Colab, **File → New notebook in Drive**. (In VS Code: open the Command Palette with Ctrl+Shift+P, or ⌘⇧P on a Mac, and run **Create: New Jupyter Notebook**.)
2. **Name it** `A3_Lastname_Firstname.ipynb`, with the assignment number. In Colab, click the name at the top left to change it.
3. **Title cell.** Add a text cell with the assignment, your name and the date:

   ```text
   # Assignment 3: Polynomial Interpolation and Its Uses
   Ada Lovelace, February 9, 2027
   ```

4. **Start cell.** Each assignment page on the website begins with a code cell headed `# Start of the notebook`. Copy it into your first code cell and run it. It imports the libraries and defines the functions and data from the chapter that the assignment uses. Assignments 5 and 7 cover two chapters in one notebook: add the second chapter's start cell where its parts begin (Part 5 in both). Assignment 6 also covers two chapters but has a single start cell.
5. **One section per part.** For each part, add a text cell with a heading such as `## Part 2. A function with a test`. If the part shows starter code, copy it into a code cell and complete it. If it shows a check cell, copy that too, run it after your code, and keep its output. Put written answers in text cells, in full sentences. The theory part of each assignment is a short proof or derivation: write it in a text cell, with math between `$` signs, for example `$|e_{n+1}| \le L|e_n|$`, or `$$ ... $$` for a displayed line.
6. **AI Acknowledgement.** End with a text cell headed `## AI Acknowledgement`, as the syllabus requires.
7. **Check and submit.** **Runtime → Restart session and run all**. Every cell must run, in order, with its output showing. Then **File → Download → Download .ipynb**, and upload that file to iCollege.

You may copy any code from the chapters into your notebook and change it: the examples are there to be reused. Say in a comment where it came from, for example `# adapted from Chapter 3, spline example`.

The **Run all** in step 7 is the real test. A notebook that only works because of cells you ran earlier, in another notebook or before you deleted them, fails there, and then fails for whoever grades it ([Appendix B.7](H-debugging.html#notebooks)).

Uploading puts a copy in your Google Drive, in a folder named **Colab Notebooks**. From then on, open it from **File → Open notebook** or from Drive.

## Saving and submitting {#save}

Colab saves notebooks in Google Drive automatically while you are connected. Three things to know:

- **Submitting.** iCollege needs the notebook file. Choose **File → Download → Download .ipynb** and upload that file. A link to the Colab notebook is not a submission.
- **Restart and run before you submit.** Choose **Runtime → Restart session and run all**, check that every cell runs, then download. The downloaded file keeps the output, which is what is graded.
- **Copies.** **File → Save a copy in Drive** makes a separate copy, useful before you try something risky. Drive also keeps older versions: **File → Revision history**.

## Data files {#files}

The runtime is a temporary computer. Its files, including any you upload, are **deleted** when the session ends. Notebooks survive because they are in Drive; data files do not, unless you put them there too.

**For one session.** Click the folder icon on the left to open the **Files** panel, and drag a file into it. It appears in `/content`, so `np.loadtxt("data.csv", delimiter=",")` finds it.

**To keep files.** Put them in Google Drive, and connect Drive to the session:

```python
from google.colab import drive
drive.mount("/content/drive")          # asks you to allow access, once per session

import numpy as np
data = np.loadtxt("/content/drive/MyDrive/math3350/cooling.csv", delimiter=",", skiprows=1)
```

Results you write under `/content/drive/MyDrive/` are saved in Drive. Everything else in `/content` disappears with the session.

## Packages {#packages}

The common scientific packages are already installed. To add another for this session, run in a cell:

```python
%pip install nbformat
```

Installed packages also disappear when the session ends, so keep the install cell at the top of the notebook. To see a version, run `import scipy; print(scipy.__version__)`. Colab's versions can differ from those on this website and on your own computer. The course code avoids features that differ between them; if something behaves differently, see [Appendix B.7](H-debugging.html#help).

## Keeping a session working {#limits}

Colab is free, but its resources are not unlimited or guaranteed.

- A session **ends when you are idle** for a while, and in any case after at most about 12 hours. You then reconnect, and must **run the cells again**: variables do not survive, even though the notebook text does.
- If Colab says that a **GPU** is available or offers to change the runtime type, ignore it. This course never needs one, and the default CPU runtime is right.
- If the notebook behaves strangely after many edits, choose **Runtime → Restart session** and run from the top. That clears hidden state, as in [Appendix B.7](H-debugging.html#notebooks).
- If you cannot connect at all, wait a few minutes or use another way to run code ([Appendix B.2](F-vscode.html#where)). A busy Colab is not an excuse for late work, so do not start an assignment an hour before it is due.

## Notebooks on GitHub {#github}

Colab can open any notebook stored on GitHub. Replace `github.com` in the notebook's address by `colab.research.google.com/github`:

```text
https://github.com/OWNER/REPOSITORY/blob/main/notebook.ipynb
https://colab.research.google.com/github/OWNER/REPOSITORY/blob/main/notebook.ipynb
```

Public notebooks open at once. For a **private** repository, such as your course repository, go to **File → Open notebook**, choose the **GitHub** tab, tick **Include private repos**, and allow Colab to read your repositories when GitHub asks.

To put your changed notebook back on GitHub, the simplest way is to download it (**File → Download → Download .ipynb**) and upload it to the repository ([Appendix B.4](J-github.html#upload)). Colab also has **File → Save a copy to GitHub**, which makes the commit for you once you authorize it.

## Sharing with your team {#share}

The **Share** button at the top right works as in Google Docs: add your teammates' email addresses and choose **Editor** or **Commenter**.

- **Comments** are the best way to ask a teammate about a cell: select the cell and click the comment icon.
- **Editing at the same time** works, but each person runs code on their own runtime, and two people changing the same cell can overwrite each other. Agree who edits which part, or each work in a copy.
- **For the project**, keep the shared, final version of code and data in your team's GitHub repository ([Appendix B.4](J-github.html)), and use Colab to run and explore it.

## AI features in Colab {#ai}

Colab offers a built-in AI assistant that can write and explain code. Under the course AI policy you may use it for coursework, not on exams, and you must describe how you used it in your AI Acknowledgement ([syllabus](syllabus.html#ai)). Check what it writes as you would check any code: run tests, compare with a known answer, look at the plot.

## Practice {#practice}

**1.** In a new notebook, put `x = 2` in one code cell and `print(x)` in the next, and run both. Then restart the session and run only the second cell. What happens, and why?

<details><summary>Answer</summary>

It fails with `NameError: name 'x' is not defined`. Restarting cleared every variable and function, although the text of the cells is still there. Run from the top to rebuild them. This is why you restart and run all before submitting.
</details>

**2.** Put a small CSV file in a folder `math3350` in your Google Drive, mount Drive in Colab, and load it with `np.loadtxt`. Then end the session (**Runtime → Disconnect and delete runtime**), reconnect, and check that the file is still in Drive but not in `/content`.

<details><summary>Answer</summary>

After reconnecting, `/content/drive` is gone until you mount Drive again, and any file you had uploaded directly to `/content` is gone for good. The file in Drive is still there.
</details>
