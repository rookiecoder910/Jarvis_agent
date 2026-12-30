package dev.ultron.luna

import android.content.*
import android.graphics.*
import android.media.AudioManager
import android.os.*
import android.view.*
import kotlin.math.*

private object Art {
    val sheets=mutableMapOf<String,Bitmap>()
    fun sheet(c:Context,name:String)=sheets.getOrPut(name) {
        c.assets.open(name+".webp").use { BitmapFactory.decodeStream(it)!! }
    }
}
class LunaView(c:Context):View(c) {
    private val ink=Paint(Paint.ANTI_ALIAS_FLAG or Paint.FILTER_BITMAP_FLAG)
    private val fx=Paint(Paint.ANTI_ALIAS_FLAG).apply{
        strokeCap=Paint.Cap.ROUND
        typeface=Typeface.DEFAULT_BOLD
    }
    private val sparkle=Path().apply{
        moveTo(0f,-7f);lineTo(2f,-2f);lineTo(6f,0f);lineTo(2f,2f)
        lineTo(0f,7f);lineTo(-2f,2f);lineTo(-6f,0f);lineTo(-2f,-2f);close()
    }
    private val confetti=intArrayOf(color("FFCB52"),color("FF9AB9"),color("98FFF3"))
    private val shadow=color("39263F")
    private val modes=listOf("listening","thinking","coding","searching","processing","celebrating","confused","battery","music")
    private val fps=intArrayOf(12,9,15,12,10,16,11,7,15)
    private val music=c.getSystemService(AudioManager::class.java)
    private val battery=c.getSystemService(BatteryManager::class.java)
    private var ambient="idle"
    private var checked=0L
    private var last=SystemClock.elapsedRealtime()
    private var drop=0L
    private var pat=0L
    private var preview=-1
    private var look=-1
    private var x0=0f
    private var y0=0f
    var moveBy:((Int,Int)->Unit)?=null
    var open:(()->Unit)?=null
    fun preview(i:Int) {
        preview=i
        drop=0
        pat=0
        last=SystemClock.elapsedRealtime()
        invalidate()
    }
    override fun onTouchEvent(e:MotionEvent):Boolean {
        val now=SystemClock.elapsedRealtime()
        val dx=e.rawX-x0
        val dy=e.rawY-y0
        when(e.actionMasked){
            MotionEvent.ACTION_DOWN -> {
                parent?.requestDisallowInterceptTouchEvent(true)
                x0=e.rawX;y0=e.rawY;last=now;preview=-1
            }
            MotionEvent.ACTION_MOVE -> {
                moveBy?.invoke(dx.toInt(),dy.toInt())
                look=(e.y/height*5).toInt().coerceIn(0,4)*8+(e.x/width*8).toInt().coerceIn(0,7)
            }
            MotionEvent.ACTION_CANCEL -> look=-1
            MotionEvent.ACTION_UP -> {
                look=-1
                last=now
                if(dy>height*.26f) {drop=now;pat=0}
                else if(abs(dx)<width*.18f && abs(dy)<height*.2f && e.y>height*.61f && open!=null) open?.invoke()
                else {pat=now;drop=0}
                performClick()
            }
        }
        return true
    }
    override fun performClick():Boolean {super.performClick();return true}
    // Draw in the same 160-unit space as the sprite, including in overlay mode.
    private fun effects(c:Canvas,mode:String,t:Float){
        fx.style=Paint.Style.FILL
        fun glyph(text:String,x:Float,y:Float,size:Float,tint:Int){
            fx.textSize=size
            fx.style=Paint.Style.STROKE
            fx.strokeWidth=3f
            fx.color=shadow
            c.drawText(text,x,y,fx)
            fx.style=Paint.Style.FILL
            fx.color=tint
            c.drawText(text,x,y,fx)
        }
        when(mode){
            "listening" -> {
                fx.style=Paint.Style.STROKE
                fx.color=color("76F5E1")
                fx.strokeWidth=2.4f
                repeat(2){
                    val r=6f+(t*14+6*it)%12f
                    c.drawArc(128-r,65-r,128+r,65+r,-60f,120f,false,fx)
                }
            }
            "thinking" -> repeat(3){
                val x=118f+11*it
                val y=26+4*sin(t*5-it)
                fx.color=shadow;c.drawCircle(x,y,5f,fx)
                fx.color=color("FFE7FA");c.drawCircle(x,y,4f,fx)
            }
            "processing" -> {
                fx.color=color("F0C1EC");c.drawRoundRect(39f,100f,121f,115f,8f,8f,fx)
                fx.color=shadow;c.drawRoundRect(40f,101f,120f,114f,7f,7f,fx)
                val x=43+25*(1+sin(t*5))
                fx.color=color("78EDDA");c.drawRoundRect(x,104f,x+24,111f,4f,4f,fx)
            }
            "celebrating" -> repeat(12){
                val a=it*PI.toFloat()/6+.3f
                val r=56+12*sin(6*t+it)
                c.save()
                c.translate(80+r*cos(a),78+r*sin(a))
                fx.color=confetti[it%3]
                c.drawPath(sparkle,fx)
                c.restore()
            }
            "confused" -> glyph("?",126f,40+4*sin(t*6),26f,color("FFDC6B"))
            "battery" -> {
                fx.color=color("FFF0ED")
                c.drawRoundRect(117f,17f,145f,33f,3f,3f,fx)
                c.drawRect(145f,22f,148f,28f,fx)
                fx.color=shadow;c.drawRoundRect(119f,19f,143f,31f,2f,2f,fx)
                fx.color=color("FF6868");c.drawRect(121f,21f,126f,29f,fx)
                glyph("z",20f,43+4*sin(t*3),21f,color("DFD3FF"))
            }
            "music" -> repeat(2){
                val x=if(it==0)18f else 128f
                val y=30+8*sin(t*6+it*3)
                fx.color=if(it==0)color("FFB8E3") else color("81E8FF")
                fx.strokeWidth=3.5f
                c.drawOval(x,y+12,x+11,y+20,fx)
                c.drawLine(x+10,y+15,x+10,y,fx)
                c.drawLine(x+10,y,x+17,y+4,fx)
            }
        }
    }
    override fun onDraw(canvas:Canvas){
        val now=SystemClock.elapsedRealtime()
        val elapsed=now-last
        if(now-checked>3500){
            checked=now
            val percent=battery.getIntProperty(BatteryManager.BATTERY_PROPERTY_CAPACITY)
            ambient=when{
                percent in 1..15 && !battery.isCharging -> "battery"
                music.isMusicActive -> "music"
                elapsed>65000 -> "sleep"
                else -> "idle"
            }
        }
        val side=min(width,height).toFloat()
        canvas.translate((width-side)/2,(height-side)/2)
        canvas.scale(side/160f,side/160f)
        fun frame(name:String,idx:Int,size:Int=140){
            val sheet=Art.sheet(context,name)
            val cols=sheet.width/size
            val x=idx%cols*size
            val y=idx/cols*size
            canvas.drawBitmap(sheet,Rect(x,y,x+size,y+size),RectF(6f,9f,154f,157f),ink)
        }
        val d=now-drop
        val t=now-pat
        val amp=if(Companion.speakingLuna) Companion.amplitude() else -1.0
        val previewing=preview>=0 && elapsed<3800
        val mode=when{
            previewing -> modes[preview]
            Companion.mode!="idle" -> Companion.mode
            Companion.celebrateUntil>now -> "celebrating"
            elapsed<6000 && ambient=="sleep" -> "idle"
            else -> ambient
        }
        val index=modes.indexOf(mode)
        when {
            look>=0 -> frame("Look",look)
            drop>0 && d<1000 -> frame("Luna",64+(d*24/1000).toInt())
            drop>0 && d<2450 -> {
                frame("Luna",88+(d/50%16).toInt())
                ink.color=Color.rgb(255,218,87)
                for(k in 0..3){
                    val angle=d*.005+k*PI/2
                    val path=Path()
                    for(j in 0..9){
                        val r=if(j%2==0)9 else 4
                        val x=(80+49*cos(angle)+sin(j*PI/5)*r).toFloat()
                        val y=(27+11*sin(angle)-cos(j*PI/5)*r).toFloat()
                        if(j==0)path.moveTo(x,y) else path.lineTo(x,y)
                    }
                    path.close()
                    canvas.drawPath(path,ink)
                }
            }
            drop>0 && d<4400 -> frame("Luna",104+(d*12/1000%16).toInt())
            pat>0 && t<2000 -> frame("Touch",48+(t*24/1000).toInt())
            amp>=0 && !previewing -> frame("Touch",96+((now/230)%3).toInt()*8+(amp*7).roundToInt().coerceIn(0,7))
            index>=0 -> {
                frame("Activities",index*16+(now*fps[index]/1000%16).toInt(),144)
                effects(canvas,mode,(now%3600000L)/1000f)
            }
            mode=="sleep" -> {
                frame("Luna",48+(now/125%16).toInt())
                ink.color=Color.rgb(213,194,255);ink.textSize=16f
                canvas.drawText("Z z",115f,34+4*sin(now*.004).toFloat(),ink)
            }
            else -> frame("Touch",(now*24/1000%48).toInt())
        }
        postInvalidateDelayed(if(mode=="sleep" && elapsed>65000)120L else 40L)
    }
}
