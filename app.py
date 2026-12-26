"""MessageLens: local desktop message triage and a what-if editing lab."""
import argparse
from predictor import MessageLens, describe

EXAMPLES = {
    'Prize message': 'Congratulations! You won a free cash prize. Call now to claim your reward!',
    'Everyday message': 'Hey, are we still meeting for lunch tomorrow? Let me know when you arrive.',
}


def run_cli():
    lens = MessageLens()
    print('MessageLens | Type a message, /examples, or /quit. Messages stay on this device.')
    while True:
        try:
            text = input('\nMessage> ')
        except (EOFError, KeyboardInterrupt):
            print('\nGoodbye.'); break
        if text.strip() == '/quit':
            break
        if text.strip() == '/examples':
            for title, example in EXAMPLES.items(): print(f'{title}: {example}')
            continue
        try:
            print(describe(lens.predict(text)))
        except ValueError as error:
            print(error)


def build_window(root):
    import tkinter as tk
    from tkinter import ttk
    lens = MessageLens()
    root.title('MessageLens - Message Triage Lab')
    root.geometry('970x740'); root.minsize(850, 680); root.configure(bg='#edf2f7')
    style = ttk.Style(root); style.theme_use('clam')
    style.configure('TButton', font=('Segoe UI', 11), padding=9)
    outer = tk.Frame(root, bg='#edf2f7', padx=28, pady=22); outer.pack(fill='both', expand=True)
    tk.Label(outer, text='MessageLens', font=('Segoe UI', 26, 'bold'), bg='#edf2f7', fg='#14364d').pack(anchor='w')
    tk.Label(outer, text='An explainable spam classifier + an instant what-if lab', font=('Segoe UI', 12), bg='#edf2f7', fg='#486476').pack(anchor='w', pady=(0,16))
    grid = tk.Frame(outer, bg='#edf2f7'); grid.pack(fill='both', expand=True)
    editors=[]; outputs=[]
    for col, title in enumerate(['1. Your original message', '2. Try an edited version']):
        grid.columnconfigure(col,weight=1)
        panel = tk.Frame(grid, bg='white', padx=14, pady=14); panel.grid(row=0,column=col,sticky='nsew',padx=(0,8) if col==0 else (8,0))
        tk.Label(panel,text=title,font=('Segoe UI',12,'bold'),bg='white',fg='#14364d').pack(anchor='w',pady=(0,8))
        editor=tk.Text(panel,height=8,width=36,wrap='word',font=('Segoe UI',11),padx=10,pady=10,relief='solid',bd=1)
        editor.pack(fill='x');editors.append(editor)
        output=tk.Label(panel,text='Enter text, then select Analyze.',font=('Segoe UI',11),bg='white',fg='#14364d',justify='left',anchor='nw',wraplength=370)
        output.pack(fill='both',expand=True,pady=(16,0));outputs.append(output)
    grid.rowconfigure(0,weight=1)
    comparison=tk.StringVar(value='Compare wording to see how the learned model responds.')
    def analyze():
        results=[]
        for editor,output in zip(editors,outputs):
            text=editor.get('1.0','end-1c')
            if not text.strip():
                output.config(text='Enter a message to analyze.');results.append(None);continue
            try:
                result=lens.predict(text);results.append(result);output.config(text=describe(result))
            except ValueError as error:
                output.config(text=str(error));results.append(None)
        if all(r and r['spam_score'] is not None for r in results):
            delta=(results[1]['spam_score']-results[0]['spam_score'])*100
            comparison.set(f'Edited version: {delta:+.1f} percentage points in spam score. Wording changes do not prove a message is safe.')
        else:comparison.set('Add two messages to compare their model scores.')
    def copy_original():
        editors[1].delete('1.0','end');editors[1].insert('1.0',editors[0].get('1.0','end-1c'))
    def sample(name):
        editors[0].delete('1.0','end');editors[0].insert('1.0',EXAMPLES[name]);analyze()
    controls=tk.Frame(outer,bg='#edf2f7');controls.pack(fill='x',pady=12)
    ttk.Button(controls,text='Analyze / Compare',command=analyze).pack(side='left',padx=(0,8))
    ttk.Button(controls,text='Copy to editing lab',command=copy_original).pack(side='left',padx=(0,8))
    for name in EXAMPLES:ttk.Button(controls,text=name,command=lambda n=name:sample(n)).pack(side='left',padx=4)
    tk.Label(outer,textvariable=comparison,wraplength=880,justify='left',font=('Segoe UI',11,'bold'),bg='#edf2f7',fg='#14364d').pack(anchor='w',pady=8)
    tk.Label(outer,text='Runs locally. Text is not saved or sent online. Trained on historical English SMS; scores are model estimates, not proof of fraud or safety.',wraplength=880,justify='left',font=('Segoe UI',10),bg='#edf2f7',fg='#486476').pack(anchor='w')
    root.bind('<Control-Return>',lambda event:analyze())
    return editors, outputs, analyze


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--cli',action='store_true');args=parser.parse_args()
    try:
        if args.cli:run_cli()
        else:
            import tkinter as tk
            root=tk.Tk();build_window(root);root.mainloop()
    except (FileNotFoundError, ImportError) as error:
        print(f'Setup error: {error}')
        raise SystemExit(1)


if __name__=='__main__':main()
