package dev.rm10.inference.ui

import androidx.compose.foundation.background
import androidx.compose.foundation.border
import androidx.compose.foundation.horizontalScroll
import androidx.compose.foundation.layout.*
import androidx.compose.foundation.rememberScrollState
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.runtime.Immutable
import androidx.compose.runtime.remember
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.draw.drawBehind
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.text.AnnotatedString
import androidx.compose.ui.text.SpanStyle
import androidx.compose.ui.text.buildAnnotatedString
import androidx.compose.ui.text.font.FontStyle
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.text.style.TextDecoration
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.em
import androidx.compose.ui.unit.sp

@Immutable
sealed interface Block {
    data class Para(val text: String) : Block
    data class Heading(val level: Int, val text: String) : Block
    data class Item(val depth: Int, val marker: String, val text: String) : Block
    data class Quote(val text: String) : Block
    data class Code(val lang: String, val text: String) : Block
    data class Table(val rows: List<List<String>>) : Block
    data object Rule : Block
}

private val headingRe = Regex("^(#{1,6})\\s+(.*)$")
private val itemRe = Regex("^(\\s*)([-*+]|\\d{1,3}[.)])\\s+(.*)$")
private val ruleRe = Regex("^\\s*([-*_])(\\s*\\1){2,}\\s*$")
private val tableSepRe = Regex("^\\s*\\|?\\s*:?-+:?\\s*(\\|\\s*:?-+:?\\s*)*\\|?\\s*$")

private fun cells(line: String) = line.trim().removePrefix("|").removeSuffix("|").split("|").map { it.trim() }

/** Small line-based parser for what chat models write. An unclosed fence counts as code, so streaming code looks right from its first line. */
fun parseMarkdown(src: String): List<Block> {
    val out = ArrayList<Block>()
    val para = ArrayList<String>()
    fun flush() { if (para.isNotEmpty()) { out += Block.Para(para.joinToString("\n")); para.clear() } }
    val lines = src.lines()
    var i = 0
    while (i < lines.size) {
        val line = lines[i]
        val t = line.trimStart()
        if (t.startsWith("```")) {
            flush()
            val indent = line.length - t.length
            val lang = t.removePrefix("```").trim()
            val body = ArrayList<String>()
            i++
            while (i < lines.size && !lines[i].trimStart().startsWith("```")) {
                val l = lines[i]
                body += l.drop(minOf(indent, l.length - l.trimStart().length)); i++
            }
            out += Block.Code(lang, body.joinToString("\n").trimEnd())
            i++; continue
        }
        if (t.startsWith("\\[") || t.startsWith("$$")) {
            val close = if (t.startsWith("\\[")) "\\]" else "$$"
            flush()
            val sb = StringBuilder(t.drop(2)); i++
            while (!sb.contains(close) && i < lines.size) { sb.append(' ').append(lines[i].trim()); i++ }
            out += Block.Para("\\(" + sb.toString().substringBefore(close).trim() + "\\)")
            sb.toString().substringAfter(close, "").trim().takeIf { it.isNotEmpty() }?.let { para += it }
            continue
        }
        val h = headingRe.find(line)
        val li = itemRe.find(line)
        when {
            line.isBlank() -> flush()
            h != null -> { flush(); out += Block.Heading(h.groupValues[1].length, h.groupValues[2].trimEnd('#', ' ')) }
            ruleRe.matches(line) -> { flush(); out += Block.Rule }
            '|' in line && i + 1 < lines.size && '-' in lines[i + 1] && tableSepRe.matches(lines[i + 1]) -> {
                flush()
                val rows = arrayListOf(cells(line)); i += 2
                while (i < lines.size && '|' in lines[i]) { rows += cells(lines[i]); i++ }
                out += Block.Table(rows); continue
            }
            li != null -> {
                flush()
                val m = li.groupValues[2]
                out += Block.Item(li.groupValues[1].length / 2, if (m[0].isDigit()) m else "•", li.groupValues[3])
            }
            t.startsWith(">") -> { flush(); out += Block.Quote(t.removePrefix(">").trim()) }
            line.startsWith("  ") && para.isEmpty() && out.lastOrNull() is Block.Item -> {      // wrapped list line
                val last = out.removeAt(out.lastIndex) as Block.Item
                out += last.copy(text = last.text + "\n" + t)
            }
            else -> para += t
        }
        i++
    }
    flush()
    return out
}

private val fracRe = Regex("\\\\[dt]?frac\\{([^{}]*)\\}\\{([^{}]*)\\}")
private val wrapRe = Regex("\\\\(?:text|mathrm|mathbf|boxed|textbf|operatorname)\\{([^{}]*)\\}")
private val texWords = mapOf(
    "times" to "×", "cdot" to "·", "div" to "÷", "approx" to "≈", "leq" to "≤", "le" to "≤", "geq" to "≥", "ge" to "≥", "neq" to "≠",
    "pm" to "±", "infty" to "∞", "pi" to "π", "Delta" to "Δ", "theta" to "θ", "alpha" to "α", "beta" to "β", "lambda" to "λ", "sum" to "∑",
    "sqrt" to "√", "rightarrow" to "→", "to" to "→", "Rightarrow" to "⇒", "implies" to "⇒", "quad" to "  ", "circ" to "°", "ldots" to "…",
    "left" to "", "right" to ""
)
private val texWordRe = Regex("\\\\([a-zA-Z]+)")
private val sup = mapOf('0' to '⁰', '1' to '¹', '2' to '²', '3' to '³', '4' to '⁴', '5' to '⁵', '6' to '⁶', '7' to '⁷', '8' to '⁸', '9' to '⁹', '-' to '⁻', 'n' to 'ⁿ')
private val supRe = Regex("\\^(?:\\{([-0-9n]+)\\}|([0-9n]))")

/** Makes simple LaTeX readable as text (fractions, powers, common symbols). Not a math typesetter. */
fun plainMath(src: String): String {
    var s = src
    repeat(3) {
        s = wrapRe.replace(s) { it.groupValues[1] }
        s = fracRe.replace(s) { m ->
            fun side(x: String) = if (x.trim().any { it in " +-*/" }) "(${x.trim()})" else x.trim()
            side(m.groupValues[1]) + "/" + side(m.groupValues[2])
        }
    }
    s = texWordRe.replace(s) { texWords[it.groupValues[1]] ?: it.groupValues[1] }
    s = supRe.replace(s) { m -> (m.groupValues[1] + m.groupValues[2]).map { sup[it] ?: it }.joinToString("") }
    return s.replace("\\,", " ").replace("\\;", " ").replace("\\%", "%").replace("\\$", "$").replace("\\ ", " ").replace("{", "").replace("}", "")
}

private val inlineRe = Regex(
    "(`+)(.+?)\\1" + "|\\\\\\((.+?)\\\\\\)" + "|\\*\\*(?=\\S)(.+?)\\*\\*" + "|(?<![\\w*])\\*(?=[^\\s*])(.+?)\\*(?!\\w)" +
        "|(?<!\\w)_(?=\\S)([^_]+?)_(?!\\w)" + "|~~(.+?)~~" + "|\\[([^\\]]+)\\]\\(([^)\\s]+)\\)" + "|\\$([^$\\n]{1,200}?)\\$(?!\\d)", RegexOption.DOT_MATCHES_ALL
)

private val longWord = Regex("[A-Za-z]{3,}")

/** `$ t = 2 $` is math, "$5 or $6" is money: a formula has LaTeX in it, or a letter or an equals sign and no plain words. */
private fun isMath(s: String) = '\\' in s || ((s.any { it.isLetter() } || '=' in s) && !longWord.containsMatchIn(s))

private fun AnnotatedString.Builder.inline(s: String, c: Palette) {
    var at = 0
    for (m in inlineRe.findAll(s)) {
        append(s.substring(at, m.range.first))
        val g = m.groupValues
        fun styled(style: SpanStyle, block: () -> Unit) { val n = pushStyle(style); block(); pop(n) }
        when {
            g[2].isNotEmpty() -> styled(SpanStyle(fontFamily = Mono, fontSize = 0.9.em, background = c.codeBg)) { append("\u2009" + g[2].trim() + "\u2009") }
            g[3].isNotEmpty() -> append(plainMath(g[3]))
            g[4].isNotEmpty() -> styled(SpanStyle(fontWeight = FontWeight.Bold)) { inline(g[4], c) }
            g[5].isNotEmpty() -> styled(SpanStyle(fontStyle = FontStyle.Italic)) { inline(g[5], c) }
            g[6].isNotEmpty() -> styled(SpanStyle(fontStyle = FontStyle.Italic)) { inline(g[6], c) }
            g[7].isNotEmpty() -> styled(SpanStyle(textDecoration = TextDecoration.LineThrough)) { append(g[7]) }
            g[10].isNotEmpty() -> append(if (isMath(g[10])) plainMath(g[10].trim()) else m.value)
            else -> styled(SpanStyle(color = c.accent, textDecoration = TextDecoration.Underline)) { append(g[8]) }
        }
        at = m.range.last + 1
    }
    append(s.substring(at))
}

@Composable
private fun rich(s: String): AnnotatedString {
    val c = Ui.c
    return remember(s, c) { buildAnnotatedString { inline(s, c) } }
}

@Composable
fun Markdown(text: String, onCopy: (String) -> Unit) {
    val blocks = remember(text) { parseMarkdown(text) }
    Column { blocks.forEachIndexed { i, b -> BlockView(b, first = i == 0, afterItem = blocks.getOrNull(i - 1) is Block.Item, onCopy) } }
}

/** Each block is its own composable with comparable input, so while a reply streams only the last block is redrawn. */
@Composable
private fun BlockView(b: Block, first: Boolean, afterItem: Boolean, onCopy: (String) -> Unit) {
    val c = Ui.c
    val top = when {
        first -> 0
        b is Block.Heading -> 18
        b is Block.Item && afterItem -> 5
        else -> 11
    }
    Box(Modifier.padding(top = top.dp)) {
        when (b) {
            is Block.Para -> Text(rich(b.text), color = c.text, style = Ui.body)
            is Block.Heading -> Text(rich(b.text), color = c.text, style = Ui.body.copy(fontWeight = FontWeight.Bold, fontSize = if (b.level <= 2) 18.5.sp else 17.sp))
            is Block.Item -> Row(Modifier.padding(start = (b.depth.coerceAtMost(4) * 18).dp)) {
                Text(b.marker, Modifier.widthIn(min = 20.dp).padding(end = 6.dp), color = c.muted, style = Ui.body)
                Text(rich(b.text), color = c.text, style = Ui.body)
            }
            is Block.Quote -> Text(
                rich(b.text), Modifier.drawBehind { drawRect(c.line, size = size.copy(width = 2.dp.toPx())) }.padding(start = 12.dp),
                color = c.muted, style = Ui.body
            )
            is Block.Code -> CodeBlock(b, onCopy)
            is Block.Table -> TableBlock(b)
            Block.Rule -> Divider()
        }
    }
}

@Composable
private fun CodeBlock(b: Block.Code, onCopy: (String) -> Unit) {
    val c = Ui.c
    Column(Modifier.fillMaxWidth().clip(R10).background(c.codeBg).border(1.dp, c.line, R10)) {
        Row(Modifier.fillMaxWidth().padding(start = 12.dp), verticalAlignment = Alignment.CenterVertically) {
            Text(b.lang.ifEmpty { "text" }, Modifier.weight(1f), color = c.muted, style = Ui.tiny)
            IconBtn(Icons.Copy, "Copy code", { onCopy(b.text) }, glyph = 17)
        }
        val parts = remember(b, c) { inParts(highlight(b.text, b.lang.lowercase(), c)) }
        Column(Modifier.horizontalScroll(rememberScrollState()).padding(start = 12.dp, end = 12.dp, bottom = 12.dp)) { parts.forEach { CodePart(it) } }
    }
}

@Composable
private fun CodePart(text: AnnotatedString) = Text(text, color = Ui.c.text, style = Ui.code, softWrap = false)

/**
 * Splits code into groups of 10 lines, each its own Text. While code streams, only the last group is laid out again,
 * so a long block does not take more and more CPU time from the engine.
 */
private fun inParts(s: AnnotatedString): List<AnnotatedString> {
    val out = ArrayList<AnnotatedString>()
    var from = 0; var lines = 0
    s.text.forEachIndexed { i, ch -> if (ch == '\n' && ++lines == 10) { out += s.subSequence(from, i); from = i + 1; lines = 0 } }
    out += s.subSequence(from, s.length)
    return out
}

@Composable
private fun TableBlock(b: Block.Table) {
    val c = Ui.c
    val cols = b.rows.maxOf { it.size }
    Row(Modifier.clip(R10).border(1.dp, c.line, R10).horizontalScroll(rememberScrollState())) {
        repeat(cols) { x ->
            Column(Modifier.width(IntrinsicSize.Max)) {
                b.rows.forEachIndexed { y, row ->
                    if (y > 0) Divider()
                    Text(
                        rich(row.getOrElse(x) { "" }), Modifier.padding(horizontal = 11.dp, vertical = 8.dp),
                        color = if (y == 0) c.muted else c.text, style = Ui.small.copy(fontWeight = if (y == 0) FontWeight.SemiBold else FontWeight.Normal),
                        softWrap = false
                    )
                }
            }
        }
    }
}

private val keywords = ("abstract and as async await auto bool boolean break case catch char class const continue def default del delete do double elif else enum " +
    "except export extends extern false False final finally float fn for from fun func function global if impl implements import in include inline int " +
    "interface is lambda let long match mut namespace new nil None nonlocal not null nullptr object or override package pass private protected pub public " +
    "raise return self short signed sizeof static struct super switch template this throw true True try type typedef typename union unsigned use using " +
    "val var virtual void volatile when where while with yield").split(" ").toHashSet()
private val hashComment = setOf("python", "py", "bash", "sh", "shell", "yaml", "yml", "toml", "ruby", "rb", "r", "makefile", "cmake", "dockerfile")
private const val STR = "\"\"\"[\\s\\S]*?(?:\"\"\"|$)|'''[\\s\\S]*?(?:'''|$)|\"(?:\\\\.|[^\"\\\\\\n])*\"?|'(?:\\\\.|[^'\\\\\\n])*'?"
private const val REST = "|(\\b\\d[\\w.]*)|([A-Za-z_]\\w*)(?=(\\s*\\()?)"
private val hashRe = Regex("(#[^\\n]*)|($STR)$REST")
private val slashRe = Regex("(//[^\\n]*|/\\*[\\s\\S]*?(?:\\*/|$))|($STR)$REST")

private fun highlight(src: String, lang: String, c: Palette): AnnotatedString {
    if (lang in setOf("", "text", "txt", "output", "markdown", "md")) return AnnotatedString(src)
    fun tint(dark: Long, light: Long) = SpanStyle(color = Color(if (c.light) light else dark))
    val comment = SpanStyle(color = c.muted)
    val string = tint(0xFFA5D6A7, 0xFF1F7A45); val number = tint(0xFFF5A97F, 0xFFA8511C)
    val kw = tint(0xFFC792EA, 0xFF7C3AED); val fn = tint(0xFF82AAFF, 0xFF1D5FC4)
    return buildAnnotatedString {
        append(src)
        for (m in (if (lang in hashComment) hashRe else slashRe).findAll(src)) {
            val g = m.groups
            val style = when {
                g[1] != null -> comment
                g[2] != null -> string
                g[3] != null -> number
                m.groupValues[4] in keywords -> kw
                g[5] != null -> fn
                else -> null
            }
            if (style != null) addStyle(style, m.range.first, m.range.last + 1)
        }
    }
}
