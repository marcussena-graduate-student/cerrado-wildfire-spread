"""ASUFM (Swin Transformer-based) for wildfire spread segmentation."""
import torch
import torch.nn as nn
import torch.nn.functional as F
import math

# ── ASUFM (Li & Rad, 2024) — 4 níveis, focal_level=2 ────────────
# Configuração original: img_size=64, patch_size=4
#   pr = [16,16] → bottleneck 4×4 = 16 tokens, dim=768

class FocalModulation(nn.Module):
    """
    Focal Modulation (Yang et al. 2022) — implementação inline.
    focal_level=2: duas escalas de depthwise conv (kernel 3 e 5).
    """
    def __init__(self, dim, focal_window=3, focal_level=2, proj_drop=0.):
        super().__init__()
        self.focal_level = focal_level
        self.f    = nn.Linear(dim, 2*dim + focal_level + 1)
        self.h    = nn.Conv2d(dim, dim, 1)
        self.proj = nn.Linear(dim, dim)
        self.proj_drop = nn.Dropout(proj_drop)
        self.focal_layers = nn.ModuleList([
            nn.Sequential(
                nn.Conv2d(dim, dim, focal_window+2*k, 1,
                          (focal_window+2*k)//2, groups=dim, bias=False),
                nn.GELU()
            ) for k in range(focal_level)
        ])

    def forward(self, x):
        B, H, W, C = x.shape
        xp    = self.f(x)
        q     = xp[..., :C]
        gates = xp[..., C:C+self.focal_level]
        g_gl  = xp[..., C+self.focal_level:C+self.focal_level+1]
        xc    = x.permute(0, 3, 1, 2)
        ctx   = torch.zeros_like(xc)
        for i, fl in enumerate(self.focal_layers):
            xc  = fl(xc)
            ctx = ctx + gates[..., i:i+1].permute(0,3,1,2).sigmoid() * xc
        ctx = ctx + g_gl.permute(0,3,1,2).sigmoid() * xc.mean(dim=(2,3), keepdim=True)
        out = q * self.h(ctx).permute(0, 2, 3, 1)
        return self.proj_drop(self.proj(out))


class WindowAttentionSwin(nn.Module):
    def __init__(self, dim, window_size, num_heads,
                 qkv_bias=True, qk_scale=None, attn_drop=0., proj_drop=0.):
        super().__init__()
        self.num_heads=num_heads; self.window_size=window_size
        head_dim=dim//num_heads; self.scale=qk_scale or head_dim**-0.5
        self.relative_position_bias_table = nn.Parameter(
            torch.zeros((2*window_size[0]-1)*(2*window_size[1]-1), num_heads))
        ch=torch.arange(window_size[0]); cw=torch.arange(window_size[1])
        coords=torch.stack(torch.meshgrid([ch,cw],indexing='ij'))
        cf=torch.flatten(coords,1)
        rel=(cf[:,:,None]-cf[:,None,:]).permute(1,2,0).contiguous()
        rel[:,:,0]+=window_size[0]-1; rel[:,:,1]+=window_size[1]-1
        rel[:,:,0]*=2*window_size[1]-1
        self.register_buffer('relative_position_index', rel.sum(-1))
        self.qkv=nn.Linear(dim,dim*3,bias=qkv_bias)
        self.attn_drop=nn.Dropout(attn_drop)
        self.proj=nn.Linear(dim,dim); self.proj_drop=nn.Dropout(proj_drop)
        trunc_normal_(self.relative_position_bias_table, std=.02)
        self.softmax=nn.Softmax(dim=-1)

    def forward(self, x, mask=None):
        B_,N,C=x.shape
        qkv=self.qkv(x).reshape(B_,N,3,self.num_heads,C//self.num_heads).permute(2,0,3,1,4)
        q,k,v=qkv[0],qkv[1],qkv[2]
        attn=(q*self.scale)@k.transpose(-2,-1)
        rpb=self.relative_position_bias_table[
            self.relative_position_index.view(-1)
        ].view(self.window_size[0]*self.window_size[1],
               self.window_size[0]*self.window_size[1],-1)
        attn=attn+rpb.permute(2,0,1).unsqueeze(0)
        if mask is not None:
            nW=mask.shape[0]
            attn=(attn.view(B_//nW,nW,self.num_heads,N,N)
                  +mask.unsqueeze(1).unsqueeze(0)).view(-1,self.num_heads,N,N)
        attn=self.attn_drop(self.softmax(attn))
        return self.proj_drop(self.proj((attn@v).transpose(1,2).reshape(B_,N,C))), attn


def _wp(x, ws):
    B,H,W,C=x.shape
    return x.view(B,H//ws,ws,W//ws,ws,C).permute(0,1,3,2,4,5).contiguous().view(-1,ws,ws,C)

def _wr(w, ws, H, W):
    B=int(w.shape[0]/(H*W/ws/ws))
    return w.view(B,H//ws,W//ws,ws,ws,-1).permute(0,1,3,2,4,5).contiguous().view(B,H,W,-1)


class SwinBlockFM(nn.Module):
    def __init__(self, dim, resolution, num_heads, window_size=4, shift_size=0,
                 mlp_ratio=4., drop=0., drop_path=0.,
                 focal=True, focal_level=2, focal_window=3, operation='+'):
        super().__init__()
        self.resolution=resolution; self.operation=operation
        H,W=resolution; self.ws=min(window_size,H,W)
        self.shift=0 if min(H,W)<=self.ws else shift_size
        self.norm1=nn.LayerNorm(dim); self.norm2=nn.LayerNorm(dim)
        self.focal=focal
        if focal:
            self.fm=FocalModulation(dim,focal_window,focal_level,drop)
        self.attn=WindowAttentionSwin(dim,to_2tuple(self.ws),num_heads,proj_drop=drop)
        self.drop_path=DropPath(drop_path) if drop_path>0 else nn.Identity()
        hd=int(dim*mlp_ratio)
        self.mlp=nn.Sequential(
            nn.Linear(dim,hd),nn.GELU(),nn.Dropout(drop),
            nn.Linear(hd,dim),nn.Dropout(drop))
        if self.shift>0:
            img_mask=torch.zeros(1,H,W,1); cnt=0
            for h in (slice(0,-self.ws),slice(-self.ws,-self.shift),slice(-self.shift,None)):
                for w_ in (slice(0,-self.ws),slice(-self.ws,-self.shift),slice(-self.shift,None)):
                    img_mask[:,h,w_,:]=cnt; cnt+=1
            mw=_wp(img_mask,self.ws).view(-1,self.ws**2)
            am=(mw.unsqueeze(1)-mw.unsqueeze(2))
            am=am.masked_fill(am!=0,-100.).masked_fill(am==0,0.)
        else: am=None
        self.register_buffer('attn_mask',am)

    def forward(self, x, y=None):
        H,W=self.resolution; B,L,C=x.shape; sc=x
        x=self.norm1(x).view(B,H,W,C)
        if self.focal: x=self.fm(x)
        if self.shift>0: x=torch.roll(x,(-self.shift,-self.shift),(1,2))
        xw=_wp(x,self.ws).view(-1,self.ws**2,C)
        aw,attention=self.attn(xw,self.attn_mask)
        x=_wr(aw.view(-1,self.ws,self.ws,C),self.ws,H,W)
        if self.shift>0: x=torch.roll(x,(self.shift,self.shift),(1,2))
        x=sc+self.drop_path(x.view(B,L,C))
        x=x+self.drop_path(self.mlp(self.norm2(x)))
        if (y is not None and isinstance(y,list)
                and len(y)==2 and y[0]=='decoder' and y[1] is not None):
            attention=(attention+y[1] if self.operation=='+'
                       else torch.mul(attention,y[1]))
        return x, attention


class PatchEmbedSwin(nn.Module):
    def __init__(self, img=64, ps=4, in_ch=N_CHANNELS, ed=96):
        super().__init__()
        self.pr=[img//ps, img//ps]
        self.num_patches=self.pr[0]**2
        self.img_size=img
        self.proj=nn.Conv2d(in_ch,ed,ps,ps)
        self.norm=nn.LayerNorm(ed)
    def forward(self, x):
        B,C,H,W=x.shape
        assert H==self.img_size and W==self.img_size, (
            f'Input {H}×{W} != model {self.img_size}×{self.img_size}')
        return self.norm(self.proj(x).flatten(2).transpose(1,2))


class PatchMergingSwin(nn.Module):
    def __init__(self, res, dim):
        super().__init__()
        self.H,self.W=res
        self.norm=nn.LayerNorm(4*dim)
        self.red=nn.Linear(4*dim,2*dim,bias=False)
    def forward(self, x):
        B,L,C=x.shape; x=x.view(B,self.H,self.W,C)
        x=torch.cat([x[:,0::2,0::2,:],x[:,1::2,0::2,:],
                     x[:,0::2,1::2,:],x[:,1::2,1::2,:]],-1)
        return self.red(self.norm(x.view(B,-1,4*C)))


class PatchExpandSwin(nn.Module):
    def __init__(self, in_res, in_dim):
        super().__init__()
        self.H,self.W=in_res
        self.exp=nn.Linear(in_dim,2*in_dim,bias=False)
        self.norm=nn.LayerNorm(in_dim//2)
    def forward(self, x):
        B,L,C=x.shape
        x=self.exp(x).view(B,self.H,self.W,-1)
        x=rearrange(x,'b h w (p1 p2 c)->b (h p1) (w p2) c',
                    p1=2,p2=2,c=x.shape[-1]//4)
        return self.norm(x.reshape(B,-1,x.shape[-1]))


class FinalExpandSwin(nn.Module):
    def __init__(self, in_res, in_dim, scale=4):
        super().__init__()
        self.H,self.W=in_res; self.scale=scale
        self.exp=nn.Linear(in_dim,scale*scale*in_dim,bias=False)
        self.norm=nn.LayerNorm(in_dim)
    def forward(self, x):
        B,L,C=x.shape
        x=self.exp(x).view(B,self.H,self.W,-1)
        x=rearrange(x,'b h w (p1 p2 c)->b (h p1) (w p2) c',
                    p1=self.scale,p2=self.scale,
                    c=x.shape[-1]//(self.scale**2))
        return self.norm(x.reshape(B,-1,x.shape[-1]))


class ASUFM(nn.Module):
    """
    Attention Swin U-Net with Focal Modulation (Li & Rad, 2024).
    Configuração original: 4 níveis, img_size=64, focal_level=2.
      pr=[16,16] → bottleneck 4×4=16 tokens, dim=768
    """
    def __init__(self,
                 in_ch        = N_CHANNELS,
                 out_ch       = 1,
                 img_size     = IMG_SIZE,
                 embed_dim    = ASUFM_EMBED_DIM,
                 depths       = ASUFM_DEPTHS,
                 num_heads    = ASUFM_HEADS,
                 window_size  = ASUFM_WINDOW,
                 patch_size   = 4,
                 mlp_ratio    = 4.,
                 drop_rate    = 0.,
                 drop_path_rate = 0.1,
                 focal        = True,
                 focal_level  = ASUFM_FOCAL_LVL,
                 focal_window = ASUFM_FOCAL_WIN,
                 operation    = '+'):
        super().__init__()
        self.nl=len(depths); self.ed=embed_dim; self.ps=patch_size
        self.pe=PatchEmbedSwin(img_size,patch_size,in_ch,embed_dim)
        pr=self.pe.pr
        dpr=[x.item() for x in torch.linspace(0,drop_path_rate,sum(depths))]

        # Encoder
        self.enc=nn.ModuleList(); self.ds=nn.ModuleList()
        for i in range(self.nl):
            di=embed_dim*(2**i); ri=(pr[0]//(2**i),pr[1]//(2**i))
            self.enc.append(nn.ModuleList([
                SwinBlockFM(di,ri,num_heads[i],window_size,
                            0 if j%2==0 else window_size//2,
                            mlp_ratio,drop_rate,
                            dpr[sum(depths[:i])+j],
                            focal,focal_level,focal_window,operation)
                for j in range(depths[i])
            ]))
            if i<self.nl-1: self.ds.append(PatchMergingSwin(ri,di))

        bot_dim=embed_dim*(2**(self.nl-1))
        bot_res=(pr[0]//(2**(self.nl-1)),pr[1]//(2**(self.nl-1)))
        self.norm_e=nn.LayerNorm(bot_dim)

        # Decoder — nl-1 passos com resolução dinâmica
        self.dec_exp=nn.ModuleList()
        self.dec_cat=nn.ModuleList()
        self.dec_blk=nn.ModuleList()
        cur_dim=bot_dim; cur_res=bot_res
        for i in range(self.nl-1):
            self.dec_exp.append(PatchExpandSwin(cur_res,cur_dim))
            out_dim=cur_dim//2
            out_res=(cur_res[0]*2,cur_res[1]*2)
            skip_lvl=self.nl-2-i
            skip_dim=embed_dim*(2**skip_lvl)
            self.dec_cat.append(nn.Linear(out_dim+skip_dim,out_dim))
            self.dec_blk.append(nn.ModuleList([
                SwinBlockFM(out_dim,out_res,num_heads[skip_lvl],window_size,
                            0 if j%2==0 else window_size//2,
                            mlp_ratio,drop_rate,
                            dpr[sum(depths[:skip_lvl])+min(j,depths[skip_lvl]-1)],
                            False,operation=operation)
                for j in range(depths[skip_lvl])
            ]))
            cur_dim=out_dim; cur_res=out_res

        self.norm_d=nn.LayerNorm(embed_dim)
        self.fe=FinalExpandSwin(cur_res,embed_dim,patch_size)
        self.out=nn.Conv2d(embed_dim,out_ch,1,bias=False)
        self.apply(self._iw)

        print(f'ASUFM: pr={pr} | nl={self.nl} | bottleneck={bot_res} '
              f'({bot_res[0]*bot_res[1]} tokens) | dim={bot_dim}')

    def _iw(self, m):
        if isinstance(m,nn.Linear):
            trunc_normal_(m.weight,std=.02)
            if m.bias is not None: nn.init.constant_(m.bias,0)
        elif isinstance(m,nn.LayerNorm):
            nn.init.constant_(m.bias,0); nn.init.constant_(m.weight,1.)

    def forward(self, x):
        x=self.pe(x); skips=[]; atts=[]
        for i,blks in enumerate(self.enc):
            skips.append(x); att=None
            for blk in blks: x,att=blk(x,['encoder'])
            atts.append(att)
            if i<self.nl-1: x=self.ds[i](x)
        x=self.norm_e(x)
        for i in range(self.nl-1):
            sk=skips[self.nl-2-i]; at=atts[self.nl-2-i]
            x=self.dec_exp[i](x)
            x=self.dec_cat[i](torch.cat([x,sk],-1))
            for blk in self.dec_blk[i]: x,_=blk(x,['decoder',at])
        x=self.norm_d(x)
        x=self.fe(x)
        B=x.shape[0]; H=W=int(math.sqrt(x.shape[1]))
        return self.out(x.view(B,H,W,-1).permute(0,3,1,2)).squeeze(1)

print('ASUFM definido (4 níveis, focal_level=2).')

