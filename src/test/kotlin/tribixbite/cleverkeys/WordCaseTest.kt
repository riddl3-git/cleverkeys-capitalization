package tribixbite.cleverkeys

import com.google.common.truth.Truth.assertThat
import com.google.common.truth.Truth.assertWithMessage
import org.junit.Assert.assertThrows
import org.junit.Test
import tribixbite.cleverkeys.swipe.geometric.CkdtDictionaryReader
import java.io.File

/** [WordCase] and the shipped German table (`scripts/build_word_case.py`). Pure tier. */
class WordCaseTest {

    private val assets = File("src/main/assets")

    private fun parse(text: String) = WordCase.parse(text.reader().buffered())

    private val german by lazy { File(assets, WordCase.assetName("de")).bufferedReader().use { WordCase.parse(it) } }

    @Test
    fun listedWordsGetTheirWrittenFormAndOthersStay() {
        val table = parse("# comment\n\nHaus\nUSA\nGmbH\n")
        assertThat(table.size).isEqualTo(3)
        assertThat(listOf("haus", "usa", "gmbh", "gehen").map(table::displayOf))
            .containsExactly("Haus", "USA", "GmbH", "gehen").inOrder()
    }

    @Test
    fun aWordThatAlreadyHasACapitalIsLeftAlone() {
        val table = parse("Haus\n")
        assertThat(table.displayOf("HAUS")).isEqualTo("HAUS")
        assertThat(table.displayOf("Haus")).isEqualTo("Haus")
    }

    @Test
    fun malformedLinesAreErrors() {
        for (bad in listOf("haus\n", "Haus\nHAUS\n", "Haus\tx\n")) {
            assertThrows(IllegalArgumentException::class.java) { parse(bad) }
        }
    }

    @Test
    fun swissSpellingRespellsKeysAndForms() {
        val swiss = parse("Straße\nMaße\nMasse\n").respelled(SwissSpelling::fold)
        assertThat(swiss.entries()).containsExactly("strasse", "Strasse", "masse", "Masse")
    }

    @Test
    fun everyGermanEntryIsAListWord() {
        val list = CkdtDictionaryReader.readEntries(File(assets, "dictionaries/de_enhanced.bin").readBytes())
            .mapTo(HashSet()) { it.word }
        assertThat(german.size).isGreaterThan(15_000)
        assertWithMessage("case table entries missing from de_enhanced.bin")
            .that(german.entries().keys - list).isEmpty()
    }

    @Test
    fun germanNounsAreCapitalisedAndAmbiguousOrClosedClassWordsAreNot() {
        for (form in listOf("Haus", "Auto", "Straße", "Geburtstag", "Zeit", "Berlin", "Montag", "USA", "Handy")) {
            assertThat(german.displayOf(form.lowercase())).isEqualTo(form)
        }
        for (word in listOf("sie", "ihr", "ihnen", "essen", "morgen", "liebe", "weg", "recht", "gehen", "schön", "grad", "hi")) {
            assertThat(german.displayOf(word)).isEqualTo(word)
        }
    }
}
