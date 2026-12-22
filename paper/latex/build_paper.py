"""Build the Chinese full-paper TeX body using only the Python standard library.

Run python build_paper.py from any directory, then XeLaTeX twice in latex/.
'all' first synchronizes the separate experiment chapter into the illustrated
manuscript. For direct manuscript edits use 'body' then 'pandoc' (legacy name).
The bilingual front matter and author declarations reside in main.tex.
"""
from pathlib import Path
import sys
import re

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
FULL = ROOT / '20_论文全文_插图版.md'
CH4 = ROOT / '11_实验章节.md'
BODY = HERE / 'body.md'
TEX = HERE / 'body.tex'


def read(path):
    return path.read_text(encoding='utf-8-sig').strip()


def write(path, content):
    path.write_text(content.strip() + '\n', encoding='utf-8')


def sync_ch4():
    draft = read(FULL)
    new = draft[:draft.index('# 4 实验')] + read(CH4) + '\n\n' + draft[draft.index('# 5 讨论'):]
    if draft != new:
        write(FULL, new)


def make_body_md():
    src = read(FULL)
    write(BODY, src[src.index('# 1 引言'):src.index('## 数据与代码')])


def inline(text):
    def plain(s):
        s = re.sub(r'([_%&#])', r'\\\1', s)
        s = s.replace('±', r'\ensuremath{\pm}').replace('−', r'\ensuremath{-}').replace('°C', r'\ensuremath{^\circ\mathrm{C}}')
        s = re.sub(r'(?<=\d) (?=\d{3}(?!\d))',lambda _:r'\,',s)
        s = re.sub(r'式 \((\d+)\)',r'式~\\eqref{eq:\1}',s)
        s = re.sub(r'(图|表) (\d+)(?!\d)', lambda m:m[1] + r'~\ref{' + ('fig:' if m[1]=='图' else 'tab:') + m[2] + '}', s)
        def cite(m):
            nums = []
            for element in m[1].split(','):
                bounds = list(map(int, re.split(r'[–-]',element)))
                nums += [f'r{i}' for i in range(bounds[0],bounds[-1]+1)]
            return r'\cite{'+','.join(nums)+'}'
        return re.sub(r'\[(\d+(?:[,–-]\d+)*)\]',cite,s)
    parts=re.split(r'(\$[^$]+\$)',text)
    if any('$' in s for s in parts[::2]):
        raise ValueError('Unbalanced math: '+text)
    return ''.join(plain(s) if k%2==0 else s for k,s in enumerate(parts))


def figure(block):
    n,caption,name = re.fullmatch(r'!\[图 (\d+)　(.*)\]\(figs/([^)]+)\)(?:\{.*?\})?',block).groups()
    if not (ROOT/'figs'/name).exists():
        raise FileNotFoundError(name)
    height = '.43' if int(n) in (1,2,3,22,28,29,30,33,34) else '.335'
    width = '1' if int(n) in (1,2,3,20,21,22,28,29,30,31,32,33,34) else '.96'
    return ('\\begin{figure}[!htbp]\n\\centering\n'
            f'\\includegraphics[width={width}\\linewidth,height={height}\\textheight,keepaspectratio]{{{name}}}\n'
            f'\\caption{{{inline(caption)}}}\\label{{fig:{n}}}\n'
            '\\end{figure}')


def table(block, rows):
    n,cap=re.fullmatch(r'\*\*表 (\d+)　(.+?)\*\*',block).groups()
    grid=[[inline(s.strip()) for s in line.strip('|').split('|')] for line in rows.splitlines()]
    if not all(len(row)==len(grid[0]) for row in grid):
        raise ValueError('Table '+n)
    fmt='l'+'r'*(len(grid[0])-1)
    if len(grid[0])==2:fmt='ll'
    gap='5pt' if len(fmt)<6 else '3.8pt'
    return '\n'.join([
        r'\begin{table}[!htbp]\centering\small',
        f'\\caption{{{inline(cap)}}}\\label{{tab:{n}}}',
        r'\setlength{\tabcolsep}{'+gap+'}',
        r'\begin{lrbox}{\qtable}\begin{tabular}{@{}'+fmt+r'@{}}\toprule',
        ' & '.join(grid[0])+r'\\\midrule',
        *[' & '.join(row)+r'\\' for row in grid[2:]],
        r'\bottomrule\end{tabular}\end{lrbox}\qtprint',
        r'\end{table}'
    ])


def bibliography(text):
    rows = [r'\FloatBarrier',r'\begin{thebibliography}{99}',r'\small\sloppy\urlstyle{same}']
    for n,entry in re.findall(r'^\[(\d+)\] (.+)$',text,re.M):
        entry=re.sub(r'\*([^*]+)\*',r'\\emph{\1}',entry)
        entry=re.sub(r'"([^"]+)"',r'“\1”',entry)
        entry=re.sub(r'(https?://\S+)\.$',lambda m:r'\href{'+m[1].replace('%',r'\%')+'}{'+('论文页面' if n=='10' else '官方文档')+'}.',entry)
        entry=re.sub(r'DOI: (\S+)\.',r'\\href{https://doi.org/\1}{\\nolinkurl{doi:\1}}.',entry)
        entry=re.sub(r'arXiv:(\d+\.\d+)',r'\\href{https://arxiv.org/abs/\1}{arXiv:\1}',entry)
        rows.append(r'\bibitem{r'+n+'} '+entry)
    return '\n'.join(rows+[r'\end{thebibliography}'])


def render():
    prose,refs=read(BODY).split('# 6 参考文献')
    blocks=iter(re.split(r'\n\s*\n',prose.strip()))
    chunks=[]
    for block in blocks:
        if block.startswith('#'):
            marks,number,title=block.split(' ',2)
            kind='section' if marks=='#' else 'subsection'
            barrier=r'\FloatBarrier' if kind=='section' or number.startswith('4.') else ''
            chunks.append(barrier+r'\needspace{5\baselineskip}'+'\n\\'+kind+'{'+title+'}')
        elif block.startswith('!['):
            chunks.append(figure(block))
        elif block.startswith('**表 '):
            chunks.append(table(block,next(blocks)))
        elif block.startswith('$$'):
            eq,n = re.fullmatch(r'\$\$(.*)\\tag\{(\d+)\}\s*\$\$',block,re.S).groups()
            chunks.append('\\begin{equation}\\label{eq:'+n+'}\n'+eq.strip()+'\n\\end{equation}')
        elif block.startswith(('|','**','- ')):
            raise ValueError('Unexpected block '+block)
        else:
            chunks.append(inline(block))
    chunks.append(bibliography(refs))
    write(TEX,'\n\n'.join(chunks))


def check():
    s=read(TEX)
    for tag in ['fig','tab','eq']:
        numbers = re.findall(r'\\label\{'+tag+r':(\d+)\}',s)
        assert list(map(int,numbers))==list(range(1,len(numbers)+1)),tag
        used=set(re.findall(r'\\(?:eq)?ref\{'+tag+r':(\d+)\}',s))
        assert used<=set(numbers), (tag, used-set(numbers))
        print(tag,len(numbers),'uncited',sorted(set(numbers)-used))
    refs=set(re.findall(r'\\bibitem\{(r\d+)\}',s))
    used={item for group in re.findall(r'\\cite\{([^}]+)\}',s) for item in group.split(',')}
    assert used<=refs,used-refs
    print('references',len(refs),'uncited',refs-used)


if __name__=='__main__':
    step=sys.argv[1] if len(sys.argv)>1 else 'all'
    if step in ('sync','all'):sync_ch4()
    if step in ('body','all'):make_body_md()
    if step in ('pandoc','all'):render()
    if step in ('post','all','pandoc'):check()

