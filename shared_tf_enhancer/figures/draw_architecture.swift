// 用 macOS 原生绘图生成可复现的中文结构图，不依赖训练环境。
import AppKit
let width = 1600.0, height = 1620.0
let image = NSImage(size: NSSize(width: width, height: height))
image.lockFocusFlipped(true)
func color(_ hex: Int) -> NSColor {
    NSColor(red: CGFloat((hex >> 16) & 255)/255, green: CGFloat((hex >> 8) & 255)/255,
            blue: CGFloat(hex & 255)/255, alpha: 1)
}
func rect(_ x: Double,_ y: Double,_ w: Double,_ h: Double,_ fill: Int,_ stroke: Int = 0xD8E1ED) {
    let p = NSBezierPath(roundedRect: NSRect(x:x,y:y,width:w,height:h), xRadius:14,yRadius:14)
    color(fill).setFill(); p.fill(); color(stroke).setStroke(); p.lineWidth=1.5; p.stroke()
}
func text(_ s: String,_ x: Double,_ y: Double,_ w: Double,_ size: Double = 23,_ bold: Bool = false,_ ink: Int = 0x172C46,_ centered: Bool = true) {
    let p = NSMutableParagraphStyle(); p.alignment = centered ? .center : .left
    p.lineSpacing = 5
    let font = NSFont.systemFont(ofSize: size, weight: bold ? .semibold : .regular)
    (s as NSString).draw(in:NSRect(x:x,y:y,width:w,height:160), withAttributes:[.font:font,.foregroundColor:color(ink),.paragraphStyle:p])
}
func line(_ points: [(Double,Double)],_ ink: Int = 0x71849C,_ arrow: Bool = true) {
    let p=NSBezierPath(); p.move(to:NSPoint(x:points[0].0,y:points[0].1))
    for (x,y) in points.dropFirst(){p.line(to:NSPoint(x:x,y:y))}
    p.lineWidth=2.5; color(ink).setStroke();p.stroke()
    if arrow, points.count > 1 {
        let a=points[points.count-2], b=points.last!, angle=atan2(b.1-a.1,b.0-a.0)
        let q=NSBezierPath(); q.move(to:NSPoint(x:b.0,y:b.1))
        q.line(to:NSPoint(x:b.0-11*cos(angle-0.42),y:b.1-11*sin(angle-0.42)))
        q.line(to:NSPoint(x:b.0-11*cos(angle+0.42),y:b.1-11*sin(angle+0.42)));q.close()
        color(ink).setFill();q.fill()
    }
}
func box(_ title:String,_ sub:String,_ x:Double,_ y:Double,_ w:Double,_ h:Double,_ fill:Int=0xFFFFFF){
    rect(x,y,w,h,fill);text(title,x+10,y+10,w-20,24,true)
    if !sub.isEmpty {text(sub,x+10,y+43,w-20,19,false,0x51677F)}
}
color(0xF3F6FB).setFill(); NSRect(x:0,y:0,width:width,height:height).fill()
text("中档模型架构 · medium",60,30,1480,38,true,0x172C46,false)
text("3 麦 · ERB 128 · D = H = 64 · 频率秩 32 · GRU · ABAB",60,88,1480,24,false,0x51677F,false)
rect(60,142,1480,60,0xE6EEF9)
text("114,050 个唯一参数     |     4 次块计算 / 2 套块权重     |     FP16 流式状态合计 99 KiB",75,157,1450,23,true)
rect(60,225,700,1225,0xFFFFFF)
rect(790,225,750,1225,0xFFFFFF)
text("01  整体数据路径",85,240,630,26,true,0x172C46,false)
text("02  单个共享块内部",815,240,690,26,true,0x172C46,false)
let x=150.0,w=490.0,cx=395.0
box("多麦复数谱输入","[B, 3, 2, 256, T] · 实部 / 虚部",x,290,w,80)
line([(cx,370),(cx,390)])
box("固定 ERB 压缩  256 → 128","低频 64 点直通；高频 192 → 64",x,390,w,80,0xE9F5F1)
line([(cx,470),(cx,490)])
box("Encoder · 因果 Conv2d","6 → 64 通道 · 3×3 · stride 1",x,490,w,80,0xE6EEF9)
text("特征布局 [B, T, 128, 64]",x,574,w,18,false,0x51677F)
line([(cx,598),(cx,617)])
box("共享块 A · 第 1 次","独立状态 h₁",x,617,w,72,0xE8E9FB)
line([(cx,689),(cx,706)])
box("共享块 B · 第 2 次","独立状态 h₂",x,706,w,72,0xFFF0DD)
line([(cx,778),(cx,795)])
box("共享块 A · 第 3 次","同一套 A 权重；独立状态 h₃",x,795,w,72,0xE8E9FB)
line([(cx,867),(cx,884)])
box("共享块 B · 第 4 次","同一套 B 权重；独立状态 h₄",x,884,w,72,0xFFF0DD)
line([(cx,956),(cx,976)])
box("Decoder · 因果 Conv2d","64 → 2 通道 · 3×3 · stride 1",x,976,w,80,0xE6EEF9)
line([(cx,1056),(cx,1076)])
box("ERB 近似重建  128 → 256","预测复数谱修正量 ΔX",x,1076,w,80,0xE9F5F1)
line([(cx,1156),(cx,1186)])
box("相加：参考麦原谱 + ΔX","参考麦旁路不经过 ERB 压缩",x,1186,w,80,0xFCE9E4)
line([(cx,1266),(cx,1296)])
box("单路增强复数谱","[B, 2, 256, T]",x,1296,w,80)
line([(150,330),(100,330),(100,1226),(150,1226)],0xC17865)
text("未压缩\n参考谱",64,1080,78,17,false,0xA45F4E)
text("不包含 STFT / iSTFT；输入已去掉 DC",125,1398,570,18,false,0x51677F)
let rx=850.0,rw=630.0
box("输入 z","[B, T, 128, 64]",rx,290,rw,75)
line([(1165,365),(1165,387)])
rect(rx,387,rw,222,0xF0F2FE)
text("频率混合分支",rx+20,399,rw-40,24,true)
text("LayerNorm（64 维特征）\n局部 DWConv：频率核 3，64 组 + 局部残差\n频率 MLP：128 → 32 → ReLU → 128\n分支输出与输入相加",rx+20,438,rw-40,22)
line([(1165,609),(1165,632)])
rect(rx,632,rw,172,0xFFF4E6)
text("通道混合分支",rx+20,645,rw-40,24,true)
text("LayerNorm（64 维特征）\n通道 MLP：64 → 128 → ReLU → 64\n分支输出与输入相加",rx+20,684,rw-40,22)
line([(1165,804),(1165,827)])
rect(rx,827,rw,222,0xEAF6F1)
text("时间递归分支",rx+20,840,rw-40,24,true)
text("LayerNorm（64 维特征）\n单向 GRU：输入 64 / 隐藏 64\n128 个频点并行；仅时间递归\nLinear：64 → 64，然后残差相加",rx+20,880,rw-40,22)
line([(1165,1049),(1165,1072)])
box("输出 z′ + 当前深度的新状态 h′","特征形状不变；h 为 [B, 128, 64]",rx,1072,rw,80)
rect(rx,1177,rw,232,0xF5F7FA)
text("流式状态与复用边界",rx+20,1190,rw-40,24,true)
text("GRU：4 份独立状态，共 64 KiB\nEncoder：缓存 2 帧，共 3 KiB\nDecoder：缓存 2 帧，共 32 KiB\n以上按 batch=1、FP16 计算",rx+20,1230,rw-40,22)
rect(60,1474,1480,104,0xE6EEF9)
text("权重共享 ≠ 状态共享。频率轴无 RNN；两个卷积均不读未来帧。",80,1489,1440,24,true)
text("固定 ERB 矩阵另占 48 KiB（FP16），不含在 99 KiB 状态内；workspace / STFT 缓冲另计。",80,1532,1440,21,false,0x51677F)
image.unlockFocus()
let bitmap=NSBitmapImageRep(data:image.tiffRepresentation!)!
try bitmap.representation(using:.png,properties:[:])!.write(to:URL(fileURLWithPath:CommandLine.arguments[1]))
