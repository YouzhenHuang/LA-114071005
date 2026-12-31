"""四大基本子空間與選擇權定價：單期市場的可重現數值實驗。

執行 python market.py 會重建 results 內的 CSV 與圖。所有金額單位均為元。
資料全由下列參數產生，不連網，不讀取行情。程式來源與數學背景見報告第六節。
"""
from pathlib import Path
import csv
import sys
import numpy as np
import scipy
from scipy.optimize import linprog
import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt, font_manager as fm

S0 = 100.0
S2 = np.array([80., 120.])
S3 = np.array([80., 100., 120.])
S5 = np.arange(80., 121., 10.)
W3 = np.array([.2, .5, .3])  # 用於衡量誤差，不是風險中立機率
TOL = 1e-8


def check(a, b):
    np.testing.assert_allclose(a, b, rtol=1e-9, atol=TOL)


def call(s, k=100.):
    return np.maximum(s-k, 0.)


def market(s, names):
    """每列是一個狀態，每欄是一種資產。F 是交割價 100 的遠期契約。"""
    asset = {
        'B': (np.ones(len(s)), 1.), 'S': (s, S0), 'F': (s-S0, 0.),
        'P90': (np.maximum(90.-s, 0.), 3.),
        'P100': (np.maximum(100.-s, 0.), 7.)
    }
    pairs = [asset[j] for j in names.split()]
    return np.column_stack([x for x, _ in pairs]), np.array([v for _, v in pairs])


def subspaces(A):
    """完整 SVD，依序回傳 Col(A)、N(A^T)、Row(A)、N(A) 的正交規範基底。"""
    U, sigma, Vt = np.linalg.svd(A, full_matrices=True)
    r = int(np.sum(sigma > max(A.shape)*np.finfo(float).eps*sigma[0]))
    return U[:, :r], U[:, r:], Vt[:r].T, Vt[r:].T


def strictly_positive(A, p):
    """最大化最小狀態價格。若最大值 > 0，則存在 q > 0 且 A.T @ q = p。"""
    m, n = A.shape
    sol = linprog(np.r_[np.zeros(m), -1.],
                  A_ub=np.c_[-np.eye(m), np.ones(m)], b_ub=np.zeros(m),
                  A_eq=np.c_[A.T, np.zeros(n)], b_eq=p,
                  bounds=(0., None), method='highs')
    if not sol.success or sol.x[-1] <= TOL:
        raise ValueError('此組報價未通過嚴格正狀態價格檢驗。')
    return sol.x[:-1]


def bounds(A, p, h):
    """先驗證基礎市場無套利。q>=0 的閉包只用來求界，不把端點當成可接受價格。"""
    strictly_positive(A, p)
    vals = []
    for sign in (1., -1.):
        sol = linprog(sign*h, A_eq=A.T, b_eq=p, bounds=(0., None), method='highs')
        if not sol.success:
            raise ArithmeticError(sol.message)
        vals.append(sign*sol.fun)
    return np.array(vals)


def fit(A, p, h, w=None):
    """自由選擇初始資金時的最小平方避險。冗餘時採最小歐氏範數解。"""
    if w is None:
        w = np.ones(len(h))/len(h)
    if np.any(w <= 0) or abs(w.sum()-1) > TOL:
        raise ValueError('權重必須嚴格為正且總和為 1。')
    x = np.linalg.lstsq(A*np.sqrt(w[:, None]), h*np.sqrt(w), rcond=None)[0]
    e = h-A@x
    check(A.T@(w*e), np.zeros(A.shape[1]))
    return x, p@x, e, np.sqrt(w@(e**2))


def budget(s, h, w, c):
    """只交易債券和股票，要求 b+100*delta=c。"""
    X = s-S0
    delta = (w@((h-c)*X))/(w@(X**2))
    x = np.array([c-S0*delta, delta])
    e = h-c-delta*X
    check(X@(w*e), 0.)
    return x, c, e, np.sqrt(w@(e**2))


def write_csv(out, name, header, rows):
    with (out / name).open('w', newline='', encoding='utf-8-sig') as f:
        writer = csv.writer(f)
        writer.writerow(header.split())
        for row in rows:
            writer.writerow([(round(float(v), 10) or 0.) if isinstance(v, (float, np.floating)) else v
                             for v in row])


def experiments(out):
    specs = [(S2,'B S'), (S3,'B S'), (S3,'B S F'), (S3,'B S P90'),
             (S3,'B S P90 F'), (S5,'B S P90'), (S5,'B S P90 P100')]
    expected = [(10,10), (0,10), (0,10), (6,6), (6,6), (6,26/3), (7,7)]
    summary, details = [], []
    for i, (s, names) in enumerate(specs):
        A, p = market(s, names)
        h = call(s)
        U, L, V, N = subspaces(A)
        r = U.shape[1]
        q = strictly_positive(A, p)
        check(A.T@q, p)
        check(N.T@p, np.zeros(N.shape[1]))
        check(U@U.T+L@L.T, np.eye(len(s)))
        check(V@V.T+N@N.T, np.eye(len(p)))
        x, cost, e, rmse = fit(A, p, h)
        check(e, L@(L.T@h))
        check(N.T@x, np.zeros(N.shape[1]))
        lo, hi = bounds(A, p, h)
        check([lo, hi], expected[i])
        exact = bool(np.linalg.norm(e) < TOL)
        assert exact == (abs(hi-lo) < TOL)
        strictly_positive(np.c_[A, h], np.r_[p, (lo+hi)/2])
        summary.append([i+1,names,len(s),len(p),r,len(s)-r,len(p)-r,
                        lo,hi,'singleton' if exact else 'open',cost,rmse])
        details.extend([[i+1,st,*row,ht,qt,ht-et,et] for st,row,ht,qt,et in
                        zip(s, np.pad(A, ((0,0),(0,4-A.shape[1]))), h, q, e)])
    write_csv(out, 'markets.csv',
              'case assets m n rank left_nullity nullity lower upper price_set ls_cost ls_rmse',summary)
    write_csv(out, 'payoffs.csv',
              'case ST col1 col2 col3 col4 H example_q ls_payoff H_minus_ls', details)

    A, p = market(S3, 'B S')
    h = call(S3)
    d = np.array([1., -2., 1.])
    check(A.T@d, [0,0])
    check(d@h, 20)
    AF, pf = market(S3, 'B S F')
    z = np.array([100., -1., 1.])
    check(AF@z, np.zeros(3))
    check(pf@z, 0.)
    AP, pp = market(S3, 'B S P90')
    check(AP@np.array([-100., 1., 2.]), h)
    check(AP.T@np.array([.3,.4,.3]), pp)
    both, prices = market(S3, 'B S P90 F')
    for pos in (np.array([-100.,1.,2.,0.]), np.array([0.,0.,2.,1.])):
        check(both@pos,h)
        check(prices@pos,6.)
    # 三狀態價格區間的上界，賣出買權再建立半股組合。
    check(A@np.array([-40.,.5])-h, [0,10,0])
    eq = fit(A,p,h)
    wt = fit(A,p,h,W3)
    fix = budget(S3,h,W3,6.)
    check(eq[2], (10/3)*d)
    check(wt[0], [-2460/49,27/49])
    check(wt[2], [300/49,-240/49,200/49])
    check(fix[0], [-48,.54])
    check(fix[3]**2, 25.68)
    rows = []
    for label, (x,c,e,loss) in [('equal',eq),('weighted',wt),('budget6',fix)]:
        rows.append([label,*x,c,*e,np.sqrt(np.mean(e**2)),np.sqrt(W3@(e**2)),np.max(np.abs(e))])
    write_csv(out,'hedges.csv',
              'method bond shares initial_cost e80 e100 e120 rmse_equal rmse_weighted max_abs',rows)
    # 等權重下，價格區間寬度和 RMSE 有共同的二階差分因子。
    strikes = []
    for K in np.arange(70., 131.):
        y = call(S3, K)
        lo, hi = bounds(A,p,y)
        x,c,e,err = fit(A,p,y)
        check([lo,hi], [max(S0-K,0), np.mean(call(S2,K))])
        check(hi-lo,abs(d@y)/2)
        check(err,abs(d@y)/np.sqrt(18))
        strikes.append([K,lo,hi,hi-lo,c,err,d@y])
    write_csv(out,'strikes.csv', 'K lower upper width ls_cost rmse curvature',strikes)

    A5, p5 = market(S5,'B S P90')
    y5 = call(S5)
    old = A5@np.array([-100.,1.,2.])
    check(y5-old,[0,10,0,0,0])
    # 上界的超額避險組合，成本 26/3。兩個狀態有嚴格正的剩餘。
    upper = np.array([-60.,2/3,2/3])
    check(p5@upper,26/3)
    check(A5@upper-y5,[0,0,20/3,10/3,0])
    x5,c5,e5,rmse5 = fit(A5,p5,y5)
    check(x5,[-66,.7,1])
    check(rmse5,np.sqrt(6))
    check(c5,7)
    Aplus, pplus = market(S5,'B S P90 P100')
    check(Aplus.T@np.array([.3,.1,.1,.3,.2]),pplus)
    check(Aplus@np.array([-100.,1.,0.,1.]),y5)
    write_csv(out,'grid.csv','ST target old_hedge old_shortfall refit refit_shortfall',
              zip(S5,y5,old,y5-old,y5-e5,e5))
    print('市場案例與無套利界限（相異時不含端點）')
    for row in summary:
        value = f'{row[7]:.4f}' if row[9]=='singleton' else f'({row[7]:.4f}, {row[8]:.4f})'
        print(f'{row[0]}  {row[1]:15}  rank={row[4]}  price={value:19}  RMSE={row[-1]:.4f}')
    print('三狀態避險比較，依序列出現金、持股、成本與加權 RMSE')
    for row in rows:
        print(f'{row[0]:10}', *(f'{row[j]:.4f}' for j in (1,2,3,8)))
    print('7 組市場、61 個履約價及投影、預算等數值檢核均通過。')
    return np.array(strikes), A@eq[0], old, y5-e5


def draw(out, strikes, projected, old, refit):
    """繪製報告三張圖。無中文字型的電腦會自動改用英文軸標籤。"""
    available = {f.name for f in fm.fontManager.ttflist}
    family = next((f for f in ('Heiti TC','PingFang TC','Microsoft JhengHei','Noto Sans CJK TC',
                               'Noto Sans CJK JP','Arial Unicode MS','Microsoft YaHei') if f in available), None)
    def tr(zh, en):
        return zh if family else en
    ink, teal, orange, dim = '#1b344a','#007671','#b95226','#526779'
    plt.rcParams.update({'font.size':10, 'axes.unicode_minus':False,
                         'font.family': ['DejaVu Sans']+([family] if family else []),
                         'text.color':ink, 'axes.labelcolor':ink, 'axes.labelsize':10.5,
                         'xtick.color':dim, 'ytick.color':dim, 'axes.edgecolor':'#BAC7CE',
                         'axes.spines.top':False, 'axes.spines.right':False,
                         'xtick.major.size':0, 'ytick.major.size':0, 'legend.frameon':False})
    def setup(ax, x, y, xt, yt):
        ax.set_axisbelow(True)
        ax.grid(axis='y', lw=.7, color='#DFE6EA')
        ax.set(xticks=xt, yticks=yt, xlabel=x, ylabel=y)
        ax.tick_params(pad=5)
    def save(fig,name):
        fig.savefig(out/name, dpi=360, facecolor='white')
        plt.close(fig)
    stock = tr('到期股價（元）','Terminal stock price')
    pay = tr('到期給付（元）','Payoff')
    H = tr('買權給付','Call payoff')
    fig, ax = plt.subplots(figsize=(6.35,2.62))
    fig.subplots_adjust(bottom=.25, left=.118, right=.97, top=.94)
    setup(ax,stock,pay,S3,[-5,0,5,10,15,20])
    ax.axhline(0,color='#9cabb5',linewidth=.9)
    ax.plot(S3,call(S3),color=ink,marker='o',mfc=ink,lw=2.1,label=H)
    ax.plot(S3,projected,color=teal,marker='s',ls='--',lw=2.,label=tr('等權最小平方組合','Least squares'))
    for j,(st,y,yp) in enumerate(zip(S3,call(S3),projected)):
        ax.plot([st,st],[y,yp],color=orange,lw=1.6,zorder=1)
        ax.annotate(f'{y-yp:+.2f}', (st,(y+yp)/2), xytext=(-7 if j<2 else 7,0),
                    ha='right' if j<2 else 'left',va='center', textcoords='offset points', color=orange)
    ax.set(xlim=(72.8,127.2), ylim=(-5,21.5))
    ax.legend(loc='upper left',handlelength=2.5,borderaxespad=.25)
    save(fig,'fig1.png')

    fig,(a,b) = plt.subplots(1,2,figsize=(6.42,2.68))
    fig.subplots_adjust(left=.082, bottom=.25, right=.98, top=.87, wspace=.33)
    K,lo,hi,width,c,err,_ = strikes.T
    for ax,title in zip((a,b),[tr('買權價格的上下界（元）','Call price bounds'),
                               tr('區間寬度與避險誤差（元）','Width and hedge error')]):
        setup(ax,tr('履約價（元）','Strike'),'', [70,80,90,100,110,120,130],
              [0,10,20,30] if ax==a else [0,2,4,6,8,10])
        ax.set_title(title,fontsize=10.5,color=ink,pad=7)
        ax.set_xlim(69,131)
        ax.tick_params(labelsize=8.6)
    a.fill_between(K,lo,hi,color='#bbe1db',alpha=.9)
    a.plot(K,hi,color=ink,lw=1.8,label=tr('上界','Upper'))
    a.plot(K,lo,color=teal,lw=1.9,ls='--',label=tr('下界','Lower'))
    a.vlines(100,0,10,lw=1.5,color=orange)
    a.scatter([100,100],[0,10],s=24,color='white',edgecolor=orange,zorder=3)
    a.annotate('10',(100,10),xytext=(4,4),textcoords='offset points',color=orange)
    a.set_ylim(-1.4,32)
    a.legend(fontsize=9,loc='upper right',borderaxespad=.25)
    b.plot(K,width,lw=2.,color=ink,label=tr('寬度','Width'))
    b.plot(K,err,lw=1.9,color=teal,ls='--',label='RMSE')
    b.scatter([100,100],[10,20/np.sqrt(18)],s=17,c=[ink,teal],zorder=3)
    b.annotate('4.71',(100,20/np.sqrt(18)),xytext=(3,5),textcoords='offset points',color=teal,fontsize=9.3)
    b.set_ylim(-.45,11)
    b.legend(fontsize=8.6,loc='upper left',borderaxespad=.07,handlelength=1.6,handletextpad=.4)
    save(fig,'fig2.png')

    fig,ax=plt.subplots(figsize=(6.35,2.65))
    fig.subplots_adjust(bottom=.25, left=.118, right=.97, top=.94)
    setup(ax,stock,pay,S5,[-10,-5,0,5,10,15,20])
    ax.axhline(0,color='#a5b5bd',lw=.85)
    ax.plot(S5,call(S5),color=ink,marker='o',ms=5.8,lw=2.2,label=H,zorder=2)
    ax.plot(S5,old,color=orange,marker='o',ms=6.7,markerfacecolor='none',ls='--',lw=1.65,
            label=tr('原三狀態組合','Old hedge'),zorder=3)
    ax.plot(S5,refit,color=teal,marker='s',ms=4.5,ls='-.',lw=1.8,
            label=tr('五狀態重新估計','Refitted hedge'),zorder=4)
    ax.annotate('', xy=(90,-.4),xytext=(90,-9.8), arrowprops=dict(arrowstyle='<->',lw=1.3,color=orange))
    ax.annotate(tr('短缺 10 元','Shortfall 10'), (93.5,-9.1), xytext=(0,0), textcoords='offset points',
                va='center',color=orange)
    ax.set(xlim=(78,122),ylim=(-11.6,21.7))
    ax.legend(loc='upper left',fontsize=9.4,borderaxespad=.2,handlelength=2.5)
    save(fig,'fig3.png')


def main(out):
    out = Path(out)
    out.mkdir(exist_ok=True, parents=True)
    print('Python',sys.version.split()[0], 'NumPy',np.__version__,
          'SciPy',scipy.__version__,'Matplotlib',matplotlib.__version__)
    data = experiments(out)
    draw(out,*data)
    print('已輸出五個 CSV 檔及三張圖。')


if __name__ == '__main__':
    main(Path(__file__).resolve().parent/'results')
