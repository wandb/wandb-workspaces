"""
Python library for programmatically working with W&B Reports API.

```python
import wandb_workspaces.reports.v2 as wr

report = wr.Report(
    entity="entity",
    project="project",
    title="An amazing title",
    description="A descriptive description.",
)

blocks = [
    wr.PanelGrid(
        panels=[
            wr.LinePlot(x="time", y="velocity"),
            wr.ScatterPlot(x="time", y="acceleration"),
        ]
    )
]

report.blocks = blocks
report.save()
```

"""

import base64
import copy
import warnings
from datetime import datetime
from typing import TYPE_CHECKING, Any, Dict, Iterable, Optional, Tuple, Union
from typing import List as LList

from annotated_types import Annotated, Ge, Le

try:
    from typing import Literal
except ImportError:
    from typing_extensions import Literal

from urllib.parse import quote, urlparse, urlunparse

import wandb
from pydantic import ConfigDict, Field, model_validator, validator
from pydantic.dataclasses import dataclass

from wandb_workspaces._graphql import execute_graphql, get_app_url
from wandb_workspaces.utils.colors import is_valid_color, transparent_color

from . import gql, internal
from ... import expr
from .internal import (
    CodeCompareDiff,
    FontSize,
    GroupAgg,
    GroupArea,
    Language,
    LegendPosition,
    LinePlotStyle,
    Mark,
    Range,
    ReportWidth,
    SmoothingType,
    PointVizMethod,
)

TextLike = Union[str, "TextWithInlineComments", "Link", "InlineLatex", "InlineCode"]
TextLikeField = Union[TextLike, LList[TextLike]]
SpecialMetricType = Union["Config", "SummaryMetric", "Metric"]
MetricType = Union[str, SpecialMetricType]
SummaryOrConfigOnlyMetric = Union[str, "Config", "SummaryMetric", "Metric"]
RunId = str

# Mirrors the FE runs-table COLUMN_LIMIT. The FE truncates beyond this on
# parse/render; the SDK only warns when a Runset's visible set reaches it.
MAX_RUNSET_VISIBLE_COLUMNS = 500


dataclass_config = ConfigDict(validate_assignment=True, extra="forbid", slots=True)


def _is_not_all_none(v):
    if v is None or v == "":
        return False
    if isinstance(v, Iterable) and not isinstance(v, str):
        return any(v not in (None, "") for v in v)
    return True


def _is_not_internal(k):
    return not k.startswith("_")


@dataclass(config=dataclass_config, repr=False)
class Base:
    def __repr__(self):
        fields = (
            f"{k}={v!r}"
            for k, v in self.__dict__.items()
            if (_is_not_all_none(v) and _is_not_internal(k))
        )
        fields_str = ", ".join(fields)
        return f"{self.__class__.__name__}({fields_str})"

    def __rich_repr__(self):
        for k, v in self.__dict__.items():
            if _is_not_all_none(v) and _is_not_internal(k):
                yield k, v

    @property
    def _model(self):
        return self.__to_model()

    @property
    def _spec(self):
        return self._model.model_dump(by_alias=True, exclude_none=True)


@dataclass(config=dataclass_config, frozen=True)
class RunsetGroupKey:
    """
    Groups runsets by a metric type and value. Part of a `RunsetGroup`.
    Specify the metric type and value to group by as key-value pairs.

    Attributes:
        key (Type[str] | Type[Config] | Type[SummaryMetric] | Type[Metric]): The metric type to group by.
        value (str): The value of the metric to group by.
    """

    key: MetricType
    value: str


@dataclass(config=dataclass_config, frozen=True)
class RunsetGroup:
    """UI element that shows a group of runsets.

    Attributes:
        runset_name (str): The name of the runset.
        keys (Tuple[RunsetGroupKey, ...]): The keys to group by.
            Pass in one or more `RunsetGroupKey`
            objects to group by.

    """

    runset_name: str
    keys: Tuple[RunsetGroupKey, ...]


@dataclass(config=dataclass_config, repr=False)
class RunSettings(Base):
    """Configure the display appearance and visibility of an individual run in a report panel grid.

    Use `RunSettings` to customize how a specific run is rendered within a `Runset`,
    including its line color and visibility in charts.

    Attributes:
        color: Display color for the run. Accepts hex format (`#ff0000`), a CSS color name (red), or an RGB string ("rgb(255,0,0)").
        disabled: If True, hide the run from charts. This is equivalent to clicking the closed-eye icon in the UI.
    """

    color: str = ""
    disabled: bool = False


@dataclass(config=dataclass_config, frozen=True)
class Metric:
    """
    A metric to display in a report that
    is logged in your project.

    Attributes:
        name(str): The name of the metric.
    """

    name: str


@dataclass(config=dataclass_config, frozen=True)
class Config:
    """
    Metrics logged to a run's config object.
    Config objects are commonly logged using `run.config[name] = ...`
    or passing a config as a dictionary of key-value pairs,
    where the key is the name of the metric and the value is
    the value of that metric.

    Attributes:
        name (str): The name of the metric.
    """

    name: str


@dataclass(config=dataclass_config, frozen=True)
class SummaryMetric:
    """A summary metric to display in a report.

    Attributes:
        name (str): The name of the metric.
    """

    name: str


@dataclass(config=dataclass_config, repr=False)
class Layout(Base):
    """The layout of a panel in a report. Adjusts the size and position of the panel.

    Attributes:
        x (int): The x position of the panel.
        y (int): The y position of the panel.
        w (int): The width of the panel.
        h (int): The height of the panel.
    """

    x: int = 0
    y: int = 0
    w: int = 8
    h: int = 6

    def _to_model(self):
        return internal.Layout(x=self.x, y=self.y, w=self.w, h=self.h)

    @classmethod
    def _from_model(cls, model: internal.Layout):
        return cls(x=model.x, y=model.y, w=model.w, h=model.h)


@dataclass(config=dataclass_config, repr=False)
class Block(Base):
    """
    INTERNAL: This class is not for public use.
    """


@dataclass(config=ConfigDict(validate_assignment=True, extra="allow", slots=True))
class UnknownBlock(Block):
    """
    INTERNAL: This class is not for public use.
    """

    def __repr__(self) -> str:
        class_name = self.__class__.__name__
        attributes = ", ".join(
            f"{key}={value!r}" for key, value in self.__dict__.items()
        )
        return f"{class_name}({attributes})"

    def _to_model(self):
        d = self.__dict__
        return internal.UnknownBlock.model_validate(d)

    @classmethod
    def _from_model(cls, model: internal.UnknownBlock):
        d = model.model_dump()
        return cls(**d)


@dataclass(config=dataclass_config, repr=False)
class TextWithInlineComments(Base):
    """A block of text with inline comments.

    Attributes:
        text (str): The text of the block.
    """

    text: str

    _inline_comments: Optional[LList[internal.InlineComment]] = Field(
        default_factory=lambda: None, repr=False
    )


@dataclass(config=dataclass_config, repr=False)
class Heading(Block):
    @classmethod
    def _from_model(cls, model: internal.Heading):
        text = _internal_children_to_text(model.children)

        blocks = None
        if model.collapsed_children:
            blocks = [_lookup(b) for b in model.collapsed_children]

        if model.level == 1:
            return H1(text=text, collapsed_blocks=blocks)
        if model.level == 2:
            return H2(text=text, collapsed_blocks=blocks)
        if model.level == 3:
            return H3(text=text, collapsed_blocks=blocks)


@dataclass(config=dataclass_config, repr=False)
class H1(Heading):
    """An H1 heading with the text specified.

    Attributes:
        text (str): The text of the heading.
        collapsed_blocks (Optional[LList["BlockTypes"]]): The blocks to show when the heading is collapsed.
    """

    text: TextLikeField = ""
    collapsed_blocks: Optional[LList["BlockTypes"]] = None

    def _to_model(self):
        collapsed_children = self.collapsed_blocks
        if collapsed_children is not None:
            collapsed_children = [b._to_model() for b in collapsed_children]

        return internal.Heading(
            level=1,
            children=_text_to_internal_children(self.text),
            collapsed_children=collapsed_children,
        )


@dataclass(config=dataclass_config, repr=False)
class H2(Heading):
    """An H2 heading with the text specified.

    Attributes:
        text (str): The text of the heading.
        collapsed_blocks (Optional[LList["BlockTypes"]]): One or more blocks to
            show when the heading is collapsed.
    """

    text: TextLikeField = ""
    collapsed_blocks: Optional[LList["BlockTypes"]] = None

    def _to_model(self):
        collapsed_children = self.collapsed_blocks
        if collapsed_children is not None:
            collapsed_children = [b._to_model() for b in collapsed_children]

        return internal.Heading(
            level=2,
            children=_text_to_internal_children(self.text),
            collapsed_children=collapsed_children,
        )


@dataclass(config=dataclass_config, repr=False)
class H3(Heading):
    """An H3 heading with the text specified.

    Attributes:
        text (str): The text of the heading.
        collapsed_blocks (Optional[LList["BlockTypes"]]): One or more blocks to
            show when the heading is collapsed.
    """

    text: TextLikeField = ""
    collapsed_blocks: Optional[LList["BlockTypes"]] = None

    def _to_model(self):
        collapsed_children = self.collapsed_blocks
        if collapsed_children is not None:
            collapsed_children = [b._to_model() for b in collapsed_children]

        return internal.Heading(
            level=3,
            children=_text_to_internal_children(self.text),
            collapsed_children=collapsed_children,
        )


@dataclass(config=dataclass_config, repr=False)
class Link(Base):
    """A link to a URL.

    Attributes:
        text (Union[str, TextWithInlineComments]): The text of the link.
        url (str): The URL the link points to.
    """

    text: Union[str, TextWithInlineComments]
    url: str

    _inline_comments: Optional[LList[internal.InlineComment]] = Field(
        default_factory=lambda: None, init=False, repr=False
    )


@dataclass(config=dataclass_config, repr=False)
class InlineLatex(Base):
    """Inline LaTeX markdown. Does not add newline
    character after the LaTeX markdown.

    Attributes:
        text (str): LaTeX markdown you want to appear in the report.
    """

    text: str


@dataclass(config=dataclass_config, repr=False)
class InlineCode(Base):
    """Inline code. Does not add newline
    character after code.

    Attributes:
        text (str): The code you want to appear in the report.
    """

    text: str


@dataclass(config=dataclass_config, repr=False)
class P(Block):
    """A paragraph of text.

    Attributes:
        text (str): The text of the paragraph.
    """

    text: TextLikeField = ""

    def _to_model(self):
        children = _text_to_internal_children(self.text)
        return internal.Paragraph(children=children)

    @classmethod
    def _from_model(cls, model: internal.Paragraph):
        pieces = _internal_children_to_text(model.children)
        return cls(text=pieces)


@dataclass(config=dataclass_config, repr=False)
class ListItem(Base):
    """
    INTERNAL: This class is not for public use.
    """

    @classmethod
    def _from_model(cls, model: internal.ListItem):
        text = _internal_children_to_text(model.children)
        if model.checked is not None:
            return CheckedListItem(text=text, checked=model.checked)
        return text
        # if model.ordered is not None:
        #     return OrderedListItem(text=text)
        # return UnorderedListItem(text=text)


@dataclass(config=dataclass_config, repr=False)
class CheckedListItem(Base):
    """A list item with a checkbox. Add one or more `CheckedListItem` within `CheckedList`.

    Attributes:
        text (str): The text of the list item.
        checked (bool): Whether the checkbox is checked. By default, set to `False`.
    """

    text: TextLikeField = ""
    checked: bool = False

    def _to_model(self):
        return internal.ListItem(
            children=[
                internal.Paragraph(children=_text_to_internal_children(self.text))
            ],
            checked=self.checked,
        )


@dataclass(config=dataclass_config, repr=False)
class OrderedListItem(Base):
    """A list item in an ordered list.

    Attributes:
        text (str): The text of the list item.
    """

    text: TextLikeField = ""

    def _to_model(self):
        return internal.ListItem(
            children=[
                internal.Paragraph(children=_text_to_internal_children(self.text))
            ],
            ordered=True,
        )


@dataclass(config=dataclass_config, repr=False)
class UnorderedListItem(Base):
    """A list item in an unordered list.

    Attributes:
        text (str): The text of the list item.
    """

    text: TextLikeField = ""

    def _to_model(self):
        return internal.ListItem(
            children=[
                internal.Paragraph(children=_text_to_internal_children(self.text))
            ],
        )


@dataclass(config=dataclass_config, repr=False)
class List(Block):
    """
    INTERNAL: This class is not for public use.
    """

    @classmethod
    def _from_model(cls, model: internal.List):
        if not model.children:
            return UnorderedList()

        item = model.children[0]
        items = [ListItem._from_model(x) for x in model.children]
        if item.checked is not None:
            return CheckedList(items=items)

        if item.ordered is not None:
            return OrderedList(items=items)

        # else unordered
        return UnorderedList(items=items)


@dataclass(config=dataclass_config, repr=False)
class CheckedList(List):
    """A list of items with checkboxes. Add one or more `CheckedListItem` within `CheckedList`.

    Attributes:
        items (LList[CheckedListItem]): A list of one or more `CheckedListItem` objects.
    """

    items: LList[CheckedListItem] = Field(default_factory=lambda: [CheckedListItem()])

    def _to_model(self):
        items = [x._to_model() for x in self.items]
        return internal.List(children=items)


@dataclass(config=dataclass_config, repr=False)
class OrderedList(List):
    """A list of items in a numbered list.

    Attributes:
        items (LList[TextLikeField]): A list of one or more `OrderedListItem` objects.
            Each item can be a string or a list of TextLike objects.
    """

    items: LList[TextLikeField] = Field(default_factory=lambda: [""])

    def _to_model(self):
        children = [OrderedListItem(li)._to_model() for li in self.items]
        return internal.List(children=children, ordered=True)


@dataclass(config=dataclass_config, repr=False)
class UnorderedList(List):
    """A list of items in a bulleted list.

    Attributes:
        items (LList[TextLikeField]): A list of one or more `UnorderedListItem` objects.
            Each item can be a string or a list of TextLike objects.
    """

    items: LList[TextLikeField] = Field(default_factory=lambda: [""])

    def _to_model(self):
        children = [UnorderedListItem(li)._to_model() for li in self.items]
        return internal.List(children=children)


@dataclass(config=dataclass_config, repr=False)
class BlockQuote(Block):
    """A block of quoted text.

    Attributes:
        text (str): The text of the block quote.
    """

    text: TextLikeField = ""

    def _to_model(self):
        return internal.BlockQuote(children=_text_to_internal_children(self.text))

    @classmethod
    def _from_model(cls, model: internal.BlockQuote):
        return cls(text=_internal_children_to_text(model.children))


@dataclass(config=dataclass_config, repr=False)
class CodeBlock(Block):
    """A block of code.

    Attributes:
        code (str): The code in the block.
        language (Optional[Language]): The language of the code. Language specified
            is used for syntax highlighting. By default, set to "python". Options include
            'javascript', 'python', 'css', 'json', 'html', 'markdown', 'yaml'.
    """

    code: TextLikeField = ""
    language: Optional[Language] = "python"

    def _to_model(self):
        return internal.CodeBlock(
            children=[
                internal.CodeLine(
                    children=_text_to_internal_children(self.code),
                    language=self.language,
                )
            ],
            language=self.language,
        )

    @classmethod
    def _from_model(cls, model: internal.CodeBlock):
        # Aggregate all lines of code into a single multiline string or TextLikeField
        lines = []
        for code_line in model.children:
            # code_line.children contains internal.Text nodes for each line
            line_text = _internal_children_to_text(code_line.children)
            lines.append(line_text)

        # If we have multiple lines, join them with newlines
        if len(lines) == 1:
            code = lines[0]
        else:
            # For multiple lines, we need to join them properly
            # If all lines are strings, join with newlines
            if all(isinstance(line, str) for line in lines):
                code = "\n".join(lines)
            else:
                # If we have mixed content, we need to preserve the structure
                # This is a complex case - for now, convert to string representation
                text_parts = []
                for i, line in enumerate(lines):
                    if isinstance(line, str):
                        text_parts.append(line)
                    elif isinstance(line, list):
                        # Handle list of mixed content
                        line_parts = []
                        for item in line:
                            if isinstance(item, str):
                                line_parts.append(item)
                            else:
                                # Preserve the original object (InlineCode, etc.)
                                line_parts.append(item)
                        if len(line_parts) == 1:
                            text_parts.append(line_parts[0])
                        else:
                            text_parts.extend(line_parts)
                    else:
                        text_parts.append(line)

                    # Add newline between lines (except for the last line)
                    if i < len(lines) - 1:
                        text_parts.append("\n")

                # If we have a single item, return it directly
                if len(text_parts) == 1:
                    code = text_parts[0]
                else:
                    code = text_parts

        return cls(code=code, language=model.language)


@dataclass(config=dataclass_config, repr=False)
class MarkdownBlock(Block):
    """A block of markdown text. Useful if you want to write text
    that uses common markdown syntax.

    Attributes:
        text (str): The markdown text.
    """

    text: str = ""

    def _to_model(self):
        return internal.MarkdownBlock(content=self.text)

    @classmethod
    def _from_model(cls, model: internal.MarkdownBlock):
        return cls(text=model.content)


@dataclass(config=dataclass_config, repr=False)
class LatexBlock(Block):
    """A block of LaTeX text.

    Attributes:
        text (str): The LaTeX text.
    """

    text: str = ""

    def _to_model(self):
        return internal.LatexBlock(content=self.text)

    @classmethod
    def _from_model(cls, model: internal.LatexBlock):
        return cls(text=model.content)


@dataclass(config=dataclass_config, repr=False)
class Image(Block):
    """A block that renders an image.

    Attributes:
        url (str): The URL of the image.
        caption (str): The caption of the image.
            Caption appears underneath the image.
    """

    url: str = "https://raw.githubusercontent.com/wandb/assets/main/wandb-logo-yellow-dots-black-wb.svg"
    caption: TextLikeField = ""

    def _to_model(self):
        has_caption = False
        children = _text_to_internal_children(self.caption)
        if children:
            has_caption = True

        return internal.Image(children=children, url=self.url, has_caption=has_caption)

    @classmethod
    def _from_model(cls, model: internal.Image):
        caption = _internal_children_to_text(model.children)
        return cls(url=model.url, caption=caption)


@dataclass(config=dataclass_config, repr=False)
class CalloutBlock(Block):
    """A block of callout text.

    Attributes:
        text (str): The callout text.
    """

    text: TextLikeField = ""

    def _to_model(self):
        return internal.CalloutBlock(
            children=[
                internal.CalloutLine(children=_text_to_internal_children(self.text))
            ]
        )

    @classmethod
    def _from_model(cls, model: internal.CalloutBlock):
        text = _internal_children_to_text(model.children[0].children)
        return cls(text=text)


@dataclass(config=dataclass_config, repr=False)
class HorizontalRule(Block):
    """HTML horizontal line."""

    def _to_model(self):
        return internal.HorizontalRule()

    @classmethod
    def _from_model(cls, model: internal.HorizontalRule):
        return cls()


@dataclass(config=dataclass_config, repr=False)
class Video(Block):
    """A block that renders a video.

    Attributes:
        url (str): The URL of the video.
    """

    url: str = "https://www.youtube.com/watch?v=krWjJcW80_A"

    def _to_model(self):
        return internal.Video(url=self.url)

    @classmethod
    def _from_model(cls, model: internal.Video):
        return cls(url=model.url)


@dataclass(config=dataclass_config, repr=False)
class Spotify(Block):
    """A block that renders a Spotify player.

    Attributes:
        spotify_id (str): The Spotify ID of the track or playlist.
    """

    spotify_id: str

    def _to_model(self):
        return internal.Spotify(spotify_id=self.spotify_id)

    @classmethod
    def _from_model(cls, model: internal.Spotify):
        return cls(spotify_id=model.spotify_id)


@dataclass(config=dataclass_config, repr=False)
class SoundCloud(Block):
    """A block that renders a SoundCloud player.

    Attributes:
        html (str): The HTML code to embed the SoundCloud player.
    """

    html: str

    def _to_model(self):
        return internal.SoundCloud(html=self.html)

    @classmethod
    def _from_model(cls, model: internal.SoundCloud):
        return cls(html=model.html)


@dataclass(config=dataclass_config, repr=False)
class GalleryReport(Base):
    """A reference to a report in the gallery.

    Attributes:
        report_id (str): The ID of the report.
    """

    report_id: str


@dataclass(config=dataclass_config, repr=False)
class GalleryURL(Base):
    """A URL to an external resource.

    Attributes:
        url (str): The URL of the resource.
        title (Optional[str]): The title of the resource.
        description (Optional[str]): The description of the resource.
        image_url (Optional[str]): The URL of an image to display.
    """

    url: str  # app accepts non-standard URL unfortunately
    title: Optional[str] = None
    description: Optional[str] = None
    image_url: Optional[str] = None


@dataclass(config=dataclass_config, repr=False)
class Gallery(Block):
    """
    A block that renders a gallery of reports and URLs.

    Attributes:
        items (List[Union[`GalleryReport`, `GalleryURL`]]): A list of
            `GalleryReport` and `GalleryURL` objects.
    """

    items: LList[Union[GalleryReport, GalleryURL]] = Field(default_factory=list)

    def _to_model(self):
        links = []
        for x in self.items:
            if isinstance(x, GalleryReport):
                link = internal.GalleryLinkReport(id=x.report_id)
            elif isinstance(x, GalleryURL):
                link = internal.GalleryLinkURL(
                    url=x.url,
                    title=x.title,
                    description=x.description,
                    image_url=x.image_url,
                )
            links.append(link)

        return internal.Gallery(links=links)

    @classmethod
    def _from_model(cls, model: internal.Gallery):
        items = []
        if model.ids:
            items = [GalleryReport(x) for x in model.ids]
        elif model.links:
            for x in model.links:
                if isinstance(x, internal.GalleryLinkReport):
                    item = GalleryReport(report_id=x.id)
                elif isinstance(x, internal.GalleryLinkURL):
                    item = GalleryURL(
                        url=x.url,
                        title=x.title,
                        description=x.description,
                        image_url=x.image_url,
                    )
                items.append(item)

        return cls(items=items)


@dataclass(config=dataclass_config, repr=False)
class OrderBy(Base):
    """A metric to order by.

    Attributes:
        name (str): The name of the metric.
        ascending (bool): Whether to sort in ascending order.
            By default set to `False`.
    """

    name: MetricType
    ascending: bool = False

    def _to_model(self):
        if isinstance(self.name, SummaryMetric):
            section = "summary"
            name = self.name.name
        elif isinstance(self.name, Config):
            section = "config"
            name = self.name.name
        else:
            section = "run"
            raw = self.name.name if isinstance(self.name, Metric) else self.name
            name = expr.to_backend_name(raw)

        return internal.SortKey(
            key=internal.SortKeyKey(section=section, name=name),
            ascending=self.ascending,
        )

    @classmethod
    def _from_model(cls, model: internal.SortKey):
        section = model.key.section
        key_name = model.key.name

        if section == "summary":
            frontend_name = SummaryMetric(key_name)
        elif section == "config":
            # Strip ".value" suffix that the backend adds after the first key segment.
            # "lr.value" → "lr", "nested.value.deep" → "nested.deep"
            parts = key_name.split(".")
            if "value" in parts:
                parts.remove("value")
            frontend_name = Config(".".join(parts))
        else:
            frontend_name = _metric_to_frontend(key_name)

        return cls(
            name=frontend_name,
            ascending=model.ascending,
        )


@dataclass(config=dataclass_config, repr=False)
class Runset(Base):
    """A set of runs to display in a panel grid.

    Attributes:
        entity (str): An entity that owns or has the correct
            permissions to the project where the runs are stored.
        project (str): The name of the project were the runs are stored.
        name (str): The name of the run set. Set to `Run set` by default.
        query (str): A query string to filter runs.
        filters (Union[str, LList[expr.FilterExpr]]): Filters to apply to runs. Can be:
            - A string expression: e.g., "Config('lr') = 0.001 and State = 'finished'"
              Supports operators: =, ==, !=, <, >, <=, >=, in, not in
            - A list of FilterExpr objects: e.g., [expr.Config('lr') == 0.001]
        groupby (LList[str]): A list of metric names to group by. Supported formats are:
            - "group" or "run.group" to group by a run attribute
            - "config.param" to group by a config parameter
            - "summary.metric" to group by a summary metric
        order (LList[OrderBy]): A list of `OrderBy` objects to order by.
        custom_run_colors (dict): A dictionary mapping run IDs (or `RunsetGroup` keys for
            grouped runs) to colors. For simple per-run colors, prefer using `run_settings`.
        run_settings (Dict[str, RunSettings]): Per-run display settings keyed by run ID.
            Use this to set colors and/or hide individual runs. See `RunSettings`.
        pinned_columns (LList[str]): Column accessors to pin to the left of
            the runs table (e.g. `["summary:accuracy", "config:lr.value"]`).
            Cols also in `hidden_columns` are stripped on save.
        visible_columns (LList[str]): Column accessors to force-show. Use with
            `lock_columns=True` to curate the visible set. On reload, this
            also includes cols set only via `column_order`.
        hidden_columns (LList[str]): Column accessors to hide. Takes
            precedence over `pinned_columns`, `visible_columns`, and
            `column_order`. On reload, may include server-seeded entries
            like `run:name`.
        column_order (LList[str]): Left-to-right column order. Under
            `lock_columns=True`, entries not in `pinned_columns` or
            `visible_columns` are dropped.
        column_widths (Dict[str, int]): Per-column pixel widths.
        lock_columns (Optional[bool]): Opt-in lock for the runs-table column
            set. `True` shows only `pinned_columns` and `visible_columns`;
            `False` or `None` (default) is permissive. Matches the lock icon
            in the runs-table toolbar.

    Column format:
        Columns are addressed as `"<section>:<name>"`:
            - `run:<attr>`: built-in run properties (e.g. `run:state`)
            - `config:<key>.value`: config keys (note the `.value` suffix)
            - `summary:<key>`: summary metrics
            - `tags:__ALL__`: run tags

    Column limit:
        The FE runs-table displays at most 500 columns. When the visible set
        (pinned + visible + column_order, minus hidden) reaches or exceeds
        500, the SDK emits a warning on save; hidden columns don't count. The
        SDK does not truncate — the full set is sent and the frontend enforces
        the limit on render.

    Example:
        ```python
        # Using string filters
        wr.Runset(
            entity="my-entity",
            project="my-project",
            filters="Config('learning_rate') = 0.001 and State = 'finished'"
        )

        # Using FilterExpr list
        wr.Runset(
            entity="my-entity",
            project="my-project",
            filters=[expr.Config("learning_rate") == 0.001]
        )
        ```
    """

    entity: str = ""
    project: str = ""
    name: str = "Run set"
    query: str = ""
    filters: Union[str, LList["expr.FilterExpr"], "expr.Or", "expr.And"] = ""
    groupby: LList[str] = Field(default_factory=list)
    order: LList[OrderBy] = Field(
        default_factory=lambda: [OrderBy("CreatedTimestamp", ascending=False)]
    )

    # custom_run_colors supports RunsetGroup tuple keys for grouped-run colors,
    # which run_settings does not handle. Kept for backward compatibility and
    # for that grouped-run use case. Plain string keys are merged into run_settings
    # automatically by the validator below.
    custom_run_colors: Dict[Union[str, Tuple[MetricType, ...]], str] = Field(
        default_factory=dict
    )

    run_settings: Dict[str, "RunSettings"] = Field(default_factory=dict)

    pinned_columns: LList[str] = Field(default_factory=list)
    visible_columns: LList[str] = Field(default_factory=list)
    hidden_columns: LList[str] = Field(default_factory=list)
    column_order: LList[str] = Field(default_factory=list)
    column_widths: Dict[str, int] = Field(default_factory=dict)
    lock_columns: Optional[bool] = None

    _id: str = Field(default_factory=internal._generate_name, init=False, repr=False)
    _selections_root: int = Field(default=1, init=False, repr=False)

    _stashed_filters_v2: Optional[dict] = Field(default=None, init=False, repr=False)
    _stashed_filter_string: Optional[str] = Field(default=None, init=False, repr=False)

    # Stashed RunFeed; lets _to_model preserve non-column fields on round-trip.
    _run_feed_loaded: Optional["internal.RunFeed"] = Field(
        default=None, init=False, repr=False
    )

    @model_validator(mode="after")
    def merge_custom_run_colors_into_run_settings(self):
        """Merge plain-string-keyed custom_run_colors into run_settings for backward compat."""
        merged = dict(self.run_settings)
        for run_id, color in self.custom_run_colors.items():
            if isinstance(run_id, str) and run_id not in merged:
                merged[run_id] = RunSettings(color=color)
        object.__setattr__(self, "run_settings", merged)
        return self

    @model_validator(mode="after")
    def convert_filterexpr_list_to_string(self):
        """Convert FilterExpr list to string expression."""
        if isinstance(self.filters, list):
            object.__setattr__(
                self, "filters", expr.filterexpr_list_to_string(self.filters)
            )
        elif isinstance(self.filters, (expr.Or, expr.And)):
            tree = expr._filter_items_to_filters_tree([self.filters])
            v2 = expr.filters_tree_to_v2(tree)
            object.__setattr__(self, "filters", expr.filters_v2_to_string(v2))
        return self

    def _to_model(self):
        project = None

        if self.entity and self.project:
            # Look up project internal ID
            r = execute_graphql(
                _get_api(),
                gql.projectInternalId,
                {
                    "entityName": self.entity,
                    "projectName": self.project,
                },
            )
            if r.get("project"):
                project = internal.Project(
                    entity_name=self.entity,
                    name=self.project,
                    id=r["project"]["internalId"],
                )
            else:
                raise ValueError(
                    f"Run set '{self.name}' project '{self.entity}/{self.project}' not found. "
                    "Please verify that the entity and project names are correct and that you have access to this project."
                )

        # selections.root determines how selections.tree is interpreted:
        #   root=1 (subtractive/All): tree entries are HIDDEN runs
        #   root=0 (additive/None):   tree entries are VISIBLE runs
        if self._selections_root == 0:
            tree_ids = [
                run_id
                for run_id, settings in self.run_settings.items()
                if not settings.disabled
            ]
        else:
            tree_ids = [
                run_id
                for run_id, settings in self.run_settings.items()
                if settings.disabled
            ]

        # Use stashed v2 dict when the filter string hasn't changed since load.
        # This preserves per-filter metadata (e.g. disabled state) that the
        # lossy string representation cannot express.
        if (
            self._stashed_filters_v2 is not None
            and self.filters == self._stashed_filter_string
        ):
            filters_value = self._stashed_filters_v2
        else:
            filters_value = expr.filters_tree_to_v2(
                expr.expr_to_filters(self.filters)  # type: ignore[arg-type] # validator ensures this is always str
            )

        pinned_raw = list(dict.fromkeys(self.pinned_columns))
        visible_raw = list(dict.fromkeys(self.visible_columns))
        hidden_cols = list(dict.fromkeys(self.hidden_columns))
        hidden_set = set(hidden_cols)

        # Hide wins over pin/visible/order.
        pinned_cols = [c for c in pinned_raw if c not in hidden_set]
        visible_cols = [c for c in visible_raw if c not in hidden_set]
        pinned_set = set(pinned_cols)
        curated_set = pinned_set | set(visible_cols)

        curated = pinned_cols + [c for c in visible_cols if c not in pinned_set]
        explicit_order = [
            c for c in dict.fromkeys(self.column_order) if c not in hidden_set
        ]
        combined_order = explicit_order + [
            c for c in curated if c not in set(explicit_order)
        ]
        if self.lock_columns:
            col_order = [c for c in combined_order if c in curated_set]
        else:
            col_order = combined_order

        # The cap applies only to visible columns (col_order == the
        # column_visible:True set). Hidden columns are column_visible:False and
        # never enter col_order, so they don't count toward the limit. We only
        # warn here — the FE enforces COLUMN_LIMIT on parse/render, so we leave
        # the full set on the wire rather than truncate and risk diverging.
        if len(col_order) >= MAX_RUNSET_VISIBLE_COLUMNS:
            if len(col_order) == MAX_RUNSET_VISIBLE_COLUMNS:
                warnings.warn(
                    f"Runset '{self.name}' has {len(col_order)} visible columns, "
                    f"at the FE display limit of {MAX_RUNSET_VISIBLE_COLUMNS} "
                    f"(hidden columns don't count). Adding more visible columns "
                    f"will exceed the cap and the frontend will not display them.",
                    stacklevel=2,
                )
            else:
                warnings.warn(
                    f"Runset '{self.name}' has {len(col_order)} visible columns "
                    f"(pinned + visible + column_order, minus hidden), exceeding "
                    f"the FE display limit of {MAX_RUNSET_VISIBLE_COLUMNS}. The "
                    f"frontend will only display the first "
                    f"{MAX_RUNSET_VISIBLE_COLUMNS}.",
                    stacklevel=2,
                )

        # FE invariant: column_visible True entries must mirror column_order.
        column_visible: Dict[str, bool] = {col: False for col in hidden_cols}
        column_visible.update({col: True for col in col_order})

        column_pinned = {col: True for col in pinned_cols}

        col_fields = {
            "column_visible": column_visible,
            "column_pinned": column_pinned,
            "column_order": col_order,
            "column_widths": dict(self.column_widths),
            "lock_columns": self.lock_columns,
        }
        # Start from the stashed RunFeed so non-column fields (page_size,
        # only_show_selected, future additions) survive round-trip.
        if self._run_feed_loaded is not None:
            run_feed = self._run_feed_loaded.model_copy(update=col_fields)
        else:
            run_feed = internal.RunFeed(**col_fields)

        obj = internal.Runset(
            project=project,
            name=self.name,
            search=internal.RunsetSearch(query=self.query),
            filters=filters_value,
            grouping=[expr.groupby_str_to_key(g) for g in self.groupby],
            sort=internal.Sort(keys=[o._to_model() for o in self.order]),
            selections=internal.RunsetSelections(
                root=self._selections_root, tree=tree_ids
            ),
            run_feed=run_feed,
        )
        obj.id = self._id
        return obj

    @classmethod
    def _from_model(cls, model: internal.Runset):
        entity = ""
        project = ""

        p = model.project
        if p is not None:
            if p.entity_name:
                entity = p.entity_name
            if p.name:
                project = p.name

        # root=1 (subtractive): tree entries are disabled (hidden)
        # root=0 (additive):    tree entries are enabled (visible)
        is_disabled = model.selections.root != 0

        run_settings = {}
        for item in model.selections.tree:
            if isinstance(item, str):
                run_settings[item] = RunSettings(disabled=is_disabled)
            else:
                for child_id in item.children:
                    run_settings[child_id] = RunSettings(disabled=is_disabled)

        if isinstance(model.filters, dict) and expr.is_filter_v2(model.filters):
            stashed_v2 = copy.deepcopy(model.filters)
            filter_string = expr.filters_v2_to_string(model.filters)
        else:
            # Legacy filters: the report was saved before v2 and hasn't been
            # opened in the UI yet (which does lazy conversion).  Convert the
            # legacy Filters tree to v2.
            stashed_v2 = expr.filters_tree_to_v2(model.filters)
            filter_string = expr.filters_v2_to_string(stashed_v2)

        rf = model.run_feed
        pinned_columns = [
            col for col, is_pinned in rf.column_pinned.items() if is_pinned
        ]
        pinned_set = set(pinned_columns)
        hidden_columns = [
            col for col, is_visible in rf.column_visible.items() if is_visible is False
        ]
        hidden_set = set(hidden_columns)
        # column_order is the FE's render list. Union it with column_visible
        # True entries (minus pin/hide) to capture cols in either source.
        visible_from_order = [
            c for c in rf.column_order if c not in pinned_set and c not in hidden_set
        ]
        visible_from_dict = [
            c
            for c, v in rf.column_visible.items()
            if v is True and c not in pinned_set and c not in set(visible_from_order)
        ]
        visible_columns = visible_from_order + visible_from_dict

        obj = cls(
            entity=entity,
            project=project,
            name=model.name,
            query=model.search.query if model.search else "",
            filters=filter_string,
            # Keep the section explicit so dotted key names are not mistaken for
            # "section.name" when groupby strings are parsed again on save.
            groupby=[
                f"{k.section}.{expr.to_frontend_name(k.name)}" for k in model.grouping
            ],
            order=[OrderBy._from_model(s) for s in model.sort.keys],
            run_settings=run_settings,
            pinned_columns=pinned_columns,
            visible_columns=visible_columns,
            hidden_columns=hidden_columns,
            column_order=list(rf.column_order),
            column_widths=dict(rf.column_widths),
            lock_columns=rf.lock_columns,
        )
        obj._id = model.id
        obj._selections_root = model.selections.root
        obj._stashed_filters_v2 = stashed_v2
        obj._stashed_filter_string = filter_string
        obj._run_feed_loaded = rf.model_copy(deep=True)
        return obj


@dataclass(config=dataclass_config, repr=False)
class Panel(Base):
    """A panel that displays a visualization in a panel grid.

    Attributes:
        layout (Layout): A `Layout` object.
    """

    layout: Layout = Field(default_factory=Layout, kw_only=True)

    _id: str = Field(
        default_factory=internal._generate_name, init=False, repr=False, kw_only=True
    )
    # `false` for a UI-customized panel loaded from a spec; None otherwise.
    _is_auto: Optional[bool] = Field(default=None, init=False, repr=False, kw_only=True)


@dataclass(config=dataclass_config, repr=False)
class PanelGrid(Block):
    """
    A grid that consists of runsets and panels. Add runsets and panels with
    `Runset` and `Panel` objects, respectively.

    Available panels include:
    `LinePlot`, `ScatterPlot`, `BarPlot`, `ScalarChart`, `CodeComparer`, `ParallelCoordinatesPlot`,
    `ParameterImportancePlot`, `RunComparer`, `MediaBrowser`, `MarkdownPanel`, `CustomChart`,
    `WeavePanel`, `WeavePanelSummaryTable`, `WeavePanelArtifactVersionedFile`.


    Attributes:
        runsets (LList["Runset"]): A list of one or more `Runset` objects.
        hide_run_sets (bool): Whether to hide the run sets of the panel grid for report viewers.
        panels (LList["PanelTypes"]): A list of one or more `Panel` objects.
        active_runset (Optional[int]): The index of the active runset tab. By default, it is set to 0.
        custom_run_colors (dict): Key-value pairs where the key is the name of a
            run and the value is a color specified by a hexadecimal value.
    """

    runsets: LList["Runset"] = Field(default_factory=lambda: [Runset()])
    hide_run_sets: bool = False
    panels: LList["PanelTypes"] = Field(default_factory=list)
    active_runset: Optional[int] = 0
    custom_run_colors: Dict[Union[RunId, RunsetGroup], Union[str, dict]] = Field(
        default_factory=dict
    )

    _open_viz: bool = Field(default_factory=lambda: True, init=False, repr=False)
    _panel_bank_sections: LList[Dict] = Field(
        default_factory=list, init=False, repr=False
    )

    def _to_model(self):
        # Merge custom_run_colors from runsets, with PanelGrid colors taking precedence
        merged_colors = {}
        for rs in self.runsets:
            # Colors from run_settings (new path)
            for run_id, settings in rs.run_settings.items():
                if settings.color:
                    merged_colors[run_id] = settings.color
            # Colors from custom_run_colors (existing, may have RunsetGroup keys)
            merged_colors.update(rs.custom_run_colors)
        merged_colors.update(self.custom_run_colors)
        merged_colors = _drop_invalid_run_colors(merged_colors)

        return internal.PanelGrid(
            metadata=internal.PanelGridMetadata(
                run_sets=[rs._to_model() for rs in self.runsets],
                hide_run_sets=self.hide_run_sets,
                panel_bank_section_config=internal.PanelBankSectionConfig(
                    panels=[p._to_model() for p in self.panels],
                ),
                panels=internal.PanelGridMetadataPanels(
                    panel_bank_config=internal.PanelBankConfig(),
                    open_viz=self._open_viz,
                ),
                custom_run_colors=_to_color_dict(merged_colors, self.runsets),
            )
        )

    @classmethod
    def _from_model(cls, model: internal.PanelGrid):
        runsets = [Runset._from_model(rs) for rs in model.metadata.run_sets]
        all_colors = _from_color_dict(model.metadata.custom_run_colors, runsets)

        panelgrid_colors = {}
        for key, color in all_colors.items():
            if isinstance(key, str):
                # If this run ID already exists in a runset's run_settings
                # (from selections.tree), add its color there too
                assigned = False
                for rs in runsets:
                    if key in rs.run_settings:
                        rs.run_settings[key].color = color
                        assigned = True
                        break
                if not assigned:
                    panelgrid_colors[key] = color
            else:
                panelgrid_colors[key] = color

        obj = cls(
            runsets=runsets,
            hide_run_sets=model.metadata.hide_run_sets,
            panels=[
                _lookup_panel(p)
                for p in model.metadata.panel_bank_section_config.panels
            ],
            active_runset=model.metadata.open_run_set,
            custom_run_colors=panelgrid_colors,
            # _panel_bank_sections=model.metadata.panel_bank_config.sections,
        )
        obj._open_viz = model.metadata.open_viz
        return obj

    @validator("panels")
    def _resolve_collisions(cls, v):  # noqa: N805
        v2 = _resolve_collisions(v)
        return v2

    @validator("runsets")
    def _validate_list_not_empty(cls, v):  # noqa: N805
        if len(v) < 1:
            raise ValueError("must have at least one runset")
        return v


@dataclass(config=dataclass_config, repr=False)
class TableOfContents(Block):
    """
    A block that contains a list of sections and subsections using
    H1, H2, and H3 HTML blocks specified in a report.
    """

    def _to_model(self):
        return internal.TableOfContents()

    @classmethod
    def _from_model(cls, model: internal.TableOfContents):
        return cls()


@dataclass(config=dataclass_config, repr=False)
class Twitter(Block):
    """A block that displays a Twitter feed.

    Attributes:
        html (str): The HTML code to display the Twitter feed.
    """

    html: str

    def _to_model(self):
        return internal.Twitter(html=self.html)

    @classmethod
    def _from_model(cls, model: internal.Twitter):
        return cls(html=model.html)


@dataclass(config=dataclass_config, repr=False)
class WeaveBlock(Block):
    """
    INTERNAL: This class is not for public use.
    """


@dataclass(config=dataclass_config)
class WeaveBlockSummaryTable(Block):
    """
    A block that shows a W&B Table, pandas DataFrame,
    plot, or other value logged to W&B. The query takes the form of

    ```python
    project('entity', 'project').runs.summary['value']
    ```

    The term "Weave" in the API name does not refer to
    the W&B Weave toolkit used for tracking and evaluating LLM.

    Attributes:
        entity (str): The entity that owns or has the
            appropriate permissions to the project where the values are logged.
        project (str): The project where the value is logged in.
        table_name (str): The name of the table, DataFrame, plot, or value.
    """

    entity: str
    project: str
    table_name: str

    def _to_model(self):
        return internal.WeaveBlock(
            config={
                "panelConfig": {
                    "exp": {
                        "nodeType": "output",
                        "type": {
                            "type": "tagged",
                            "tag": {
                                "type": "tagged",
                                "tag": {
                                    "type": "typedDict",
                                    "propertyTypes": {
                                        "entityName": "string",
                                        "projectName": "string",
                                    },
                                },
                                "value": {
                                    "type": "typedDict",
                                    "propertyTypes": {"project": "project"},
                                },
                            },
                            "value": {
                                "type": "list",
                                "objectType": {
                                    "type": "tagged",
                                    "tag": {
                                        "type": "typedDict",
                                        "propertyTypes": {"run": "run"},
                                    },
                                    "value": {
                                        "type": "union",
                                        "members": [
                                            {
                                                "type": "file",
                                                "extension": "json",
                                                "wbObjectType": {
                                                    "type": "table",
                                                    "columnTypes": {},
                                                },
                                            },
                                            "none",
                                        ],
                                    },
                                },
                            },
                        },
                        "fromOp": {
                            "name": "pick",
                            "inputs": {
                                "obj": {
                                    "nodeType": "output",
                                    "type": {
                                        "type": "tagged",
                                        "tag": {
                                            "type": "tagged",
                                            "tag": {
                                                "type": "typedDict",
                                                "propertyTypes": {
                                                    "entityName": "string",
                                                    "projectName": "string",
                                                },
                                            },
                                            "value": {
                                                "type": "typedDict",
                                                "propertyTypes": {"project": "project"},
                                            },
                                        },
                                        "value": {
                                            "type": "list",
                                            "objectType": {
                                                "type": "tagged",
                                                "tag": {
                                                    "type": "typedDict",
                                                    "propertyTypes": {"run": "run"},
                                                },
                                                "value": {
                                                    "type": "union",
                                                    "members": [
                                                        {
                                                            "type": "typedDict",
                                                            "propertyTypes": {
                                                                "_wandb": {
                                                                    "type": "typedDict",
                                                                    "propertyTypes": {
                                                                        "runtime": "number"
                                                                    },
                                                                }
                                                            },
                                                        },
                                                        {
                                                            "type": "typedDict",
                                                            "propertyTypes": {
                                                                "_step": "number",
                                                                "table": {
                                                                    "type": "file",
                                                                    "extension": "json",
                                                                    "wbObjectType": {
                                                                        "type": "table",
                                                                        "columnTypes": {},
                                                                    },
                                                                },
                                                                "_wandb": {
                                                                    "type": "typedDict",
                                                                    "propertyTypes": {
                                                                        "runtime": "number"
                                                                    },
                                                                },
                                                                "_runtime": "number",
                                                                "_timestamp": "number",
                                                            },
                                                        },
                                                        {
                                                            "type": "typedDict",
                                                            "propertyTypes": {},
                                                        },
                                                    ],
                                                },
                                            },
                                        },
                                    },
                                    "fromOp": {
                                        "name": "run-summary",
                                        "inputs": {
                                            "run": {
                                                "nodeType": "output",
                                                "type": {
                                                    "type": "tagged",
                                                    "tag": {
                                                        "type": "tagged",
                                                        "tag": {
                                                            "type": "typedDict",
                                                            "propertyTypes": {
                                                                "entityName": "string",
                                                                "projectName": "string",
                                                            },
                                                        },
                                                        "value": {
                                                            "type": "typedDict",
                                                            "propertyTypes": {
                                                                "project": "project"
                                                            },
                                                        },
                                                    },
                                                    "value": {
                                                        "type": "list",
                                                        "objectType": "run",
                                                    },
                                                },
                                                "fromOp": {
                                                    "name": "project-runs",
                                                    "inputs": {
                                                        "project": {
                                                            "nodeType": "output",
                                                            "type": {
                                                                "type": "tagged",
                                                                "tag": {
                                                                    "type": "typedDict",
                                                                    "propertyTypes": {
                                                                        "entityName": "string",
                                                                        "projectName": "string",
                                                                    },
                                                                },
                                                                "value": "project",
                                                            },
                                                            "fromOp": {
                                                                "name": "root-project",
                                                                "inputs": {
                                                                    "entityName": {
                                                                        "nodeType": "const",
                                                                        "type": "string",
                                                                        "val": self.entity,
                                                                    },
                                                                    "projectName": {
                                                                        "nodeType": "const",
                                                                        "type": "string",
                                                                        "val": self.project,
                                                                    },
                                                                },
                                                            },
                                                        }
                                                    },
                                                },
                                            }
                                        },
                                    },
                                },
                                "key": {
                                    "nodeType": "const",
                                    "type": "string",
                                    "val": self.table_name,
                                },
                            },
                        },
                        "__userInput": True,
                    }
                }
            }
        )

    @classmethod
    def _from_model(cls, model: internal.WeaveBlock):
        inputs = internal._get_weave_block_inputs(model.config)
        entity = inputs["obj"]["fromOp"]["inputs"]["run"]["fromOp"]["inputs"][
            "project"
        ]["fromOp"]["inputs"]["entityName"]["val"]
        project = inputs["obj"]["fromOp"]["inputs"]["run"]["fromOp"]["inputs"][
            "project"
        ]["fromOp"]["inputs"]["projectName"]["val"]
        table_name = inputs["key"]["val"]
        return cls(entity=entity, project=project, table_name=table_name)


@dataclass(config=dataclass_config)
class WeaveBlockArtifactVersionedFile(Block):
    """
    A block that shows a versioned file logged to a W&B artifact. The query takes the form of

    ```python
    project('entity', 'project').artifactVersion('name', 'version').file('file-name')
    ```

    The term "Weave" in the API name does not refer to
    the W&B Weave toolkit used for tracking and evaluating LLM.

    Attributes:
        entity (str): The entity that owns or has the
            appropriate permissions to the project where the artifact is stored.
        project (str): The project where the artifact is stored.
        artifact (str): The name of the artifact to retrieve.
        version (str): The version of the artifact to retrieve.
        file (str): The name of the file stored in the artifact to retrieve.
    """

    # TODO: Replace with actual weave blocks when ready
    entity: str
    project: str
    artifact: str
    version: str
    file: str

    def _to_model(self):
        return internal.WeaveBlock(
            config={
                "panelConfig": {
                    "exp": {
                        "nodeType": "output",
                        "type": {
                            "type": "tagged",
                            "tag": {
                                "type": "tagged",
                                "tag": {
                                    "type": "typedDict",
                                    "propertyTypes": {
                                        "entityName": "string",
                                        "projectName": "string",
                                    },
                                },
                                "value": {
                                    "type": "typedDict",
                                    "propertyTypes": {
                                        "project": "project",
                                        "artifactName": "string",
                                        "artifactVersionAlias": "string",
                                    },
                                },
                            },
                            "value": {
                                "type": "file",
                                "extension": "json",
                                "wbObjectType": {"type": "table", "columnTypes": {}},
                            },
                        },
                        "fromOp": {
                            "name": "artifactVersion-file",
                            "inputs": {
                                "artifactVersion": {
                                    "nodeType": "output",
                                    "type": {
                                        "type": "tagged",
                                        "tag": {
                                            "type": "tagged",
                                            "tag": {
                                                "type": "typedDict",
                                                "propertyTypes": {
                                                    "entityName": "string",
                                                    "projectName": "string",
                                                },
                                            },
                                            "value": {
                                                "type": "typedDict",
                                                "propertyTypes": {
                                                    "project": "project",
                                                    "artifactName": "string",
                                                    "artifactVersionAlias": "string",
                                                },
                                            },
                                        },
                                        "value": "artifactVersion",
                                    },
                                    "fromOp": {
                                        "name": "project-artifactVersion",
                                        "inputs": {
                                            "project": {
                                                "nodeType": "output",
                                                "type": {
                                                    "type": "tagged",
                                                    "tag": {
                                                        "type": "typedDict",
                                                        "propertyTypes": {
                                                            "entityName": "string",
                                                            "projectName": "string",
                                                        },
                                                    },
                                                    "value": "project",
                                                },
                                                "fromOp": {
                                                    "name": "root-project",
                                                    "inputs": {
                                                        "entityName": {
                                                            "nodeType": "const",
                                                            "type": "string",
                                                            "val": self.entity,
                                                        },
                                                        "projectName": {
                                                            "nodeType": "const",
                                                            "type": "string",
                                                            "val": self.project,
                                                        },
                                                    },
                                                },
                                            },
                                            "artifactName": {
                                                "nodeType": "const",
                                                "type": "string",
                                                "val": self.artifact,
                                            },
                                            "artifactVersionAlias": {
                                                "nodeType": "const",
                                                "type": "string",
                                                "val": self.version,
                                            },
                                        },
                                    },
                                },
                                "path": {
                                    "nodeType": "const",
                                    "type": "string",
                                    "val": self.file,
                                },
                            },
                        },
                        "__userInput": True,
                    }
                }
            }
        )

    @classmethod
    def _from_model(cls, model: internal.WeaveBlock):
        inputs = internal._get_weave_block_inputs(model.config)
        entity = inputs["artifactVersion"]["fromOp"]["inputs"]["project"]["fromOp"][
            "inputs"
        ]["entityName"]["val"]
        project = inputs["artifactVersion"]["fromOp"]["inputs"]["project"]["fromOp"][
            "inputs"
        ]["projectName"]["val"]
        artifact = inputs["artifactVersion"]["fromOp"]["inputs"]["artifactName"]["val"]
        version = inputs["artifactVersion"]["fromOp"]["inputs"]["artifactVersionAlias"][
            "val"
        ]
        file = inputs["path"]["val"]
        return cls(
            entity=entity,
            project=project,
            artifact=artifact,
            version=version,
            file=file,
        )


@dataclass(config=dataclass_config)
class WeaveBlockArtifact(Block):
    """
    A block that shows an artifact logged to W&B. The query takes the form of

    ```python
    project('entity', 'project').artifact('artifact-name')
    ```

    The term "Weave" in the API name does not refer to
    the W&B Weave toolkit used for tracking and evaluating LLM.

    Attributes:
        entity (str): The entity that owns or has the appropriate
            permissions to the project where the artifact is stored.
        project (str): The project where the artifact is stored.
        artifact (str): The name of the artifact to retrieve.
        tab Literal["overview", "metadata", "usage", "files", "lineage"]: The
            tab to display in the artifact panel.
    """

    # TODO: Replace with actual weave blocks when ready
    entity: str
    project: str
    artifact: str
    tab: Literal["overview", "metadata", "usage", "files", "lineage"] = "overview"

    def _to_model(self):
        return internal.WeaveBlock(
            config={
                "panelConfig": {
                    "exp": {
                        "nodeType": "output",
                        "type": {
                            "type": "tagged",
                            "tag": {
                                "type": "tagged",
                                "tag": {
                                    "type": "typedDict",
                                    "propertyTypes": {
                                        "entityName": "string",
                                        "projectName": "string",
                                    },
                                },
                                "value": {
                                    "type": "typedDict",
                                    "propertyTypes": {
                                        "project": "project",
                                        "artifactName": "string",
                                    },
                                },
                            },
                            "value": "artifact",
                        },
                        "fromOp": {
                            "name": "project-artifact",
                            "inputs": {
                                "project": {
                                    "nodeType": "output",
                                    "type": {
                                        "type": "tagged",
                                        "tag": {
                                            "type": "typedDict",
                                            "propertyTypes": {
                                                "entityName": "string",
                                                "projectName": "string",
                                            },
                                        },
                                        "value": "project",
                                    },
                                    "fromOp": {
                                        "name": "root-project",
                                        "inputs": {
                                            "entityName": {
                                                "nodeType": "const",
                                                "type": "string",
                                                "val": self.entity,
                                            },
                                            "projectName": {
                                                "nodeType": "const",
                                                "type": "string",
                                                "val": self.project,
                                            },
                                        },
                                    },
                                },
                                "artifactName": {
                                    "nodeType": "const",
                                    "type": "string",
                                    "val": self.artifact,
                                },
                            },
                        },
                        "__userInput": True,
                    },
                    "panelInputType": {
                        "type": "tagged",
                        "tag": {
                            "type": "tagged",
                            "tag": {
                                "type": "typedDict",
                                "propertyTypes": {
                                    "entityName": "string",
                                    "projectName": "string",
                                },
                            },
                            "value": {
                                "type": "typedDict",
                                "propertyTypes": {
                                    "project": "project",
                                    "artifactName": "string",
                                },
                            },
                        },
                        "value": "artifact",
                    },
                    "panelConfig": {
                        "tabConfigs": {"overview": {"selectedTab": self.tab}}
                    },
                }
            }
        )

    @classmethod
    def _from_model(cls, model: internal.WeaveBlock):
        inputs = internal._get_weave_block_inputs(model.config)
        entity = inputs["project"]["fromOp"]["inputs"]["entityName"]["val"]
        project = inputs["project"]["fromOp"]["inputs"]["projectName"]["val"]
        artifact = inputs["artifactName"]["val"]
        tab = model.config["panelConfig"]["panelConfig"]["tabConfigs"]["overview"].get(
            "selectedTab", "overview"
        )
        return cls(entity=entity, project=project, artifact=artifact, tab=tab)


defined_weave_blocks = [
    WeaveBlockSummaryTable,
    WeaveBlockArtifactVersionedFile,
    WeaveBlockArtifact,
]


BlockTypes = Union[
    H1,
    H2,
    H3,
    P,
    CodeBlock,
    MarkdownBlock,
    LatexBlock,
    Image,
    UnorderedList,
    OrderedList,
    CheckedList,
    CalloutBlock,
    Video,
    HorizontalRule,
    Spotify,
    SoundCloud,
    Gallery,
    PanelGrid,
    TableOfContents,
    BlockQuote,
    Twitter,
    WeaveBlock,
    WeaveBlockSummaryTable,
    WeaveBlockArtifactVersionedFile,
    WeaveBlockArtifact,
    UnknownBlock,
]


block_mapping = {
    internal.Paragraph: P,
    internal.CalloutBlock: CalloutBlock,
    internal.CodeBlock: CodeBlock,
    internal.Gallery: Gallery,
    internal.Heading: Heading,
    internal.HorizontalRule: HorizontalRule,
    internal.Image: Image,
    internal.LatexBlock: LatexBlock,
    internal.List: List,
    internal.MarkdownBlock: MarkdownBlock,
    internal.PanelGrid: PanelGrid,
    internal.TableOfContents: TableOfContents,
    internal.Video: Video,
    internal.BlockQuote: BlockQuote,
    internal.Spotify: Spotify,
    internal.Twitter: Twitter,
    internal.SoundCloud: SoundCloud,
    internal.WeaveBlock: WeaveBlock,
    internal.UnknownBlock: UnknownBlock,
}


@dataclass(config=dataclass_config, repr=False)
class GradientPoint(Base):
    """
    A point in a gradient.

    Attributes:
        color: The color of the point.
        offset: The position of the point in the gradient. The value should be between 0 and 100.
    """

    color: Annotated[str, internal.ColorStrConstraints]
    offset: Annotated[float, Ge(0), Le(100)] = 0

    def _to_model(self):
        return internal.GradientPoint(color=self.color, offset=self.offset)

    @classmethod
    def _from_model(cls, model: internal.GradientPoint):
        return cls(color=model.color, offset=model.offset)


@dataclass(config=dataclass_config, repr=False)
class LinePlot(Panel):
    """
    A panel object with 2D line plots.

    Attributes:
        title (Optional[str]): The text that appears at the top of the plot.
        x (Optional[MetricType]): The name of a metric logged to your W&B project that the
            report pulls information from. The metric specified is used for the x-axis.
        y (LList[MetricType]): One or more metrics logged to your W&B project that the report pulls
            information from. The metric specified is used for the y-axis.
        range_x (Tuple[float | `None`, float | `None`]): Tuple that specifies the range of the x-axis.
        range_y (Tuple[float | `None`, float | `None`]): Tuple that specifies the range of the y-axis.
        log_x (Optional[bool]): Plots the x-coordinates using a base-10 logarithmic scale.
        log_y (Optional[bool]): Plots the y-coordinates using a base-10 logarithmic scale.
        title_x (Optional[str]): The label of the x-axis.
        title_y (Optional[str]): The label of the y-axis.
        ignore_outliers (Optional[bool]): If set to `True`, do not plot outliers.
        groupby (Optional[Union[str, Config, Metric]]): Group runs by a key. A bare
            string or `wr.Metric(...)` names a run-level attribute (e.g. "Group");
            `wr.Config(...)` names a config key. A bare string matching an
            attribute name resolves to the attribute, not a config key.
        groupby_aggfunc (Optional[GroupAgg]): Aggregate runs with specified
            function. Options include "mean", "min", "max", "median", "sum", "samples", or `None`.
        groupby_rangefunc (Optional[GroupArea]):  Group runs based on a range. Options
            include "minmax", "stddev", "stderr", "none", "samples", or `None`.
        smoothing_factor (Optional[float]): The smoothing factor to apply to the
            smoothing type. Accepted values range between 0 and 1.
        smoothing_type Optional[SmoothingType]: Apply a filter based on the specified
            distribution. Options include "exponentialTimeWeighted", "exponential",
            "gaussian", "average", or "none".
        smoothing_show_original (Optional[bool]):   If set to `True`, show the original data.
        max_runs_to_show (Optional[int]): The maximum number of runs to show on the line plot.
        custom_expressions (Optional[LList[str]]): Custom expressions to apply to the data.
        plot_type Optional[LinePlotStyle]: The type of line plot to generate.
            Options include "line", "stacked-area", or "pct-area".
        font_size Optional[FontSize]: The size of the line plot's font.
            Options include "small", "medium", "large", "auto", or `None`.
        legend_position Optional[LegendPosition]: Where to place the legend.
            Options include "north", "south", "east", "west", or `None`.
        legend_template (Optional[str]): The template for the legend.
        aggregate (Optional[bool]): If set to `True`, aggregate the data.
        xaxis_expression (Optional[str]): The expression for the x-axis.
        xaxis_format (Optional[str]): The format for the x-axis. This option
            appears if you define a custom metric. For example,
            you can specify 'datetime' to format the x-axis as a date and time.
        legend_fields (Optional[LList[str]]): The fields to include in the legend.
       metric_regex (Optional[str]): Regular expression pattern to match y-axis metrics.
           The backend will use this pattern to select matching metrics.
       point_visualization_method (Optional[PointVizMethod]): The method used to aggregate
           points when there are too many to display. Options include "bucketing-gorilla" (buckets
           data points and shows min, max, avg per bucket to preserve outliers and spikes) or
           "sampling" (randomly samples points for faster rendering but may miss outliers).
        line_titles (Optional[Dict[str, str]]): Per-series display titles. Keys use the format "{runId}:{metricName}".
        line_colors (Optional[Dict[str, Any]]): Per-series colors. Keys use the format "{runId}:{metricName}".
        line_widths (Optional[Dict[str, float]]): Per-series line widths. Keys use the format "{runId}:{metricName}".
        line_marks (Optional[Dict[str, Mark]]): Per-series dash styles. Keys use the format "{runId}:{metricName}".
            Valid values: "solid", "dashed", "dotted", "dotdash", "dotdotdash", "points".
    """

    title: Optional[str] = None
    x: Optional[MetricType] = "Step"
    y: LList[MetricType] = Field(default_factory=list)
    range_x: Range = Field(default_factory=lambda: (None, None))
    range_y: Range = Field(default_factory=lambda: (None, None))
    log_x: Optional[bool] = None
    log_y: Optional[bool] = None
    title_x: Optional[str] = None
    title_y: Optional[str] = None
    ignore_outliers: Optional[bool] = None
    groupby: Optional[Union[str, Config, Metric]] = None
    groupby_aggfunc: Optional[GroupAgg] = None
    groupby_rangefunc: Optional[GroupArea] = None
    smoothing_factor: Optional[float] = None
    smoothing_type: Optional[SmoothingType] = None
    smoothing_show_original: Optional[bool] = None
    max_runs_to_show: Optional[int] = None
    custom_expressions: Optional[LList[str]] = None
    plot_type: Optional[LinePlotStyle] = None
    font_size: Optional[FontSize] = None
    legend_position: Optional[LegendPosition] = None
    legend_template: Optional[str] = None
    aggregate: Optional[bool] = None
    xaxis_expression: Optional[str] = None
    xaxis_format: Optional[str] = None
    legend_fields: Optional[LList[str]] = None
    metric_regex: Optional[str] = None
    point_visualization_method: Optional[PointVizMethod] = None
    line_titles: Optional[Dict[str, str]] = None
    line_colors: Optional[Dict[str, Any]] = None
    line_widths: Optional[Dict[str, float]] = None
    line_marks: Optional[Dict[str, Mark]] = None

    def _to_model(self):
        return internal.LinePlot(
            config=internal.LinePlotConfig(
                chart_title=self.title,
                x_axis=_metric_to_backend(self.x),
                metrics=[_metric_to_backend(name) for name in _listify(self.y)],
                x_axis_min=self.range_x[0],
                x_axis_max=self.range_x[1],
                y_axis_min=self.range_y[0],
                y_axis_max=self.range_y[1],
                x_log_scale=self.log_x,
                y_log_scale=self.log_y,
                x_axis_title=self.title_x,
                y_axis_title=self.title_y,
                ignore_outliers=self.ignore_outliers,
                group_by=_metric_to_backend_groupby(self.groupby),
                group_agg=self.groupby_aggfunc,
                group_area=self.groupby_rangefunc,
                smoothing_weight=self.smoothing_factor,
                smoothing_type=self.smoothing_type,
                show_original_after_smoothing=self.smoothing_show_original,
                limit=self.max_runs_to_show,
                expressions=self.custom_expressions,
                plot_type=self.plot_type,
                font_size=self.font_size,
                legend_position=self.legend_position,
                legend_template=self.legend_template,
                aggregate=self.groupby not in (None, "None") or self.aggregate,
                x_expression=self.xaxis_expression,
                x_axis_format=self.xaxis_format,
                legend_fields=self.legend_fields,
                metric_regex=self.metric_regex,
                use_metric_regex=True if self.metric_regex else None,
                point_visualization_method=self.point_visualization_method,
                override_series_titles=self.line_titles,
                override_colors=_normalize_color_overrides(self.line_colors),
                override_line_widths=self.line_widths,
                override_marks=self.line_marks,
            ),
            id=self._id,
            is_auto=self._is_auto,
            layout=self.layout._to_model(),
        )

    @classmethod
    def _from_model(cls, model: internal.LinePlot):
        # Create object manually setting all attributes
        obj = cls.__new__(cls)

        object.__setattr__(obj, "title", model.config.chart_title)
        object.__setattr__(obj, "x", _metric_to_frontend(model.config.x_axis))
        object.__setattr__(
            obj, "y", [_metric_to_frontend(name) for name in model.config.metrics]
        )
        object.__setattr__(
            obj, "range_x", (model.config.x_axis_min, model.config.x_axis_max)
        )
        object.__setattr__(
            obj, "range_y", (model.config.y_axis_min, model.config.y_axis_max)
        )
        object.__setattr__(obj, "log_x", model.config.x_log_scale)
        object.__setattr__(obj, "log_y", model.config.y_log_scale)
        object.__setattr__(obj, "title_x", model.config.x_axis_title)
        object.__setattr__(obj, "title_y", model.config.y_axis_title)
        object.__setattr__(obj, "ignore_outliers", model.config.ignore_outliers)
        object.__setattr__(
            obj, "groupby", _metric_to_frontend_groupby(model.config.group_by)
        )
        object.__setattr__(obj, "groupby_aggfunc", model.config.group_agg)
        object.__setattr__(obj, "groupby_rangefunc", model.config.group_area)
        object.__setattr__(obj, "smoothing_factor", model.config.smoothing_weight)
        object.__setattr__(obj, "smoothing_type", model.config.smoothing_type)
        object.__setattr__(
            obj, "smoothing_show_original", model.config.show_original_after_smoothing
        )
        object.__setattr__(obj, "max_runs_to_show", model.config.limit)
        object.__setattr__(obj, "custom_expressions", model.config.expressions)
        object.__setattr__(obj, "plot_type", model.config.plot_type)
        object.__setattr__(obj, "font_size", model.config.font_size)
        object.__setattr__(obj, "legend_position", model.config.legend_position)
        object.__setattr__(obj, "legend_template", model.config.legend_template)
        object.__setattr__(obj, "aggregate", model.config.aggregate)
        object.__setattr__(obj, "xaxis_expression", model.config.x_expression)
        object.__setattr__(obj, "xaxis_format", model.config.x_axis_format)
        object.__setattr__(obj, "layout", Layout._from_model(model.layout))
        object.__setattr__(obj, "legend_fields", model.config.legend_fields)
        object.__setattr__(obj, "metric_regex", model.config.metric_regex)
        object.__setattr__(obj, "_id", model.id)
        object.__setattr__(obj, "_is_auto", model.is_auto)
        object.__setattr__(
            obj, "point_visualization_method", model.config.point_visualization_method
        )
        object.__setattr__(obj, "line_titles", model.config.override_series_titles)
        object.__setattr__(obj, "line_colors", model.config.override_colors)
        object.__setattr__(obj, "line_widths", model.config.override_line_widths)
        object.__setattr__(obj, "line_marks", model.config.override_marks)
        return obj


@dataclass(config=dataclass_config, repr=False)
class ScatterPlot(Panel):
    """
    A panel object that shows a 2D or 3D scatter plot.

    Arguments:
        title (Optional[str]): The text that appears at the top of the plot.
        x Optional[SummaryOrConfigOnlyMetric]: The name of a metric logged to your W&B project that the
            report pulls information from. The metric specified is used for the x-axis.
        y Optional[SummaryOrConfigOnlyMetric]:  One or more metrics logged to your W&B project that the report pulls
            information from. Metrics specified are plotted within the y-axis.
        z Optional[SummaryOrConfigOnlyMetric]:
        range_x (Tuple[float | `None`, float | `None`]): Tuple that specifies the range of the x-axis.
        range_y (Tuple[float | `None`, float | `None`]): Tuple that specifies the range of the y-axis.
        range_z (Tuple[float | `None`, float | `None`]): Tuple that specifies the range of the z-axis.
        log_x (Optional[bool]): Plots the x-coordinates using a base-10 logarithmic scale.
        log_y (Optional[bool]): Plots the y-coordinates using a base-10 logarithmic scale.
        log_z (Optional[bool]): Plots the z-coordinates using a base-10 logarithmic scale.
        running_ymin (Optional[bool]):  Apply a moving average or rolling mean.
        running_ymax (Optional[bool]): Apply a moving average or rolling mean.
        running_ymean (Optional[bool]): Apply a moving average or rolling mean.
        legend_template (Optional[str]):  A string that specifies the format of the legend.
        gradient (Optional[LList[GradientPoint]]):  A list of gradient points that specify the color gradient of the plot.
        font_size (Optional[FontSize]): The size of the line plot's font.
            Options include "small", "medium", "large", "auto", or `None`.
        regression (Optional[bool]): If `True`, a regression line is plotted on the scatter plot.
    """

    title: Optional[str] = None
    x: Optional[SummaryOrConfigOnlyMetric] = None
    y: Optional[SummaryOrConfigOnlyMetric] = None
    z: Optional[SummaryOrConfigOnlyMetric] = None
    range_x: Range = Field(default_factory=lambda: (None, None))
    range_y: Range = Field(default_factory=lambda: (None, None))
    range_z: Range = Field(default_factory=lambda: (None, None))
    log_x: Optional[bool] = None
    log_y: Optional[bool] = None
    log_z: Optional[bool] = None
    running_ymin: Optional[bool] = None
    running_ymax: Optional[bool] = None
    running_ymean: Optional[bool] = None
    legend_template: Optional[str] = None
    gradient: Optional[LList[GradientPoint]] = None
    font_size: Optional[FontSize] = None
    regression: Optional[bool] = None

    def _to_model(self):
        custom_gradient = self.gradient
        if custom_gradient is not None:
            custom_gradient = [cgp._to_model() for cgp in self.gradient]

        return internal.ScatterPlot(
            config=internal.ScatterPlotConfig(
                chart_title=self.title,
                x_axis=_metric_to_backend_pc(self.x),
                y_axis=_metric_to_backend_pc(self.y),
                z_axis=_metric_to_backend_pc(self.z),
                x_axis_min=self.range_x[0],
                x_axis_max=self.range_x[1],
                y_axis_min=self.range_y[0],
                y_axis_max=self.range_y[1],
                z_axis_min=self.range_z[0],
                z_axis_max=self.range_z[1],
                x_axis_log_scale=self.log_x,
                y_axis_log_scale=self.log_y,
                z_axis_log_scale=self.log_z,
                show_min_y_axis_line=self.running_ymin,
                show_max_y_axis_line=self.running_ymax,
                show_avg_y_axis_line=self.running_ymean,
                legend_template=self.legend_template,
                custom_gradient=custom_gradient,
                font_size=self.font_size,
                show_linear_regression=self.regression,
            ),
            layout=self.layout._to_model(),
            id=self._id,
            is_auto=self._is_auto,
        )

    @classmethod
    def _from_model(cls, model: internal.ScatterPlot):
        gradient = model.config.custom_gradient
        if gradient is not None:
            gradient = [GradientPoint._from_model(cgp) for cgp in gradient]

        obj = cls(
            title=model.config.chart_title,
            x=_metric_to_frontend_pc(model.config.x_axis),
            y=_metric_to_frontend_pc(model.config.y_axis),
            z=_metric_to_frontend_pc(model.config.z_axis),
            range_x=(model.config.x_axis_min, model.config.x_axis_max),
            range_y=(model.config.y_axis_min, model.config.y_axis_max),
            range_z=(model.config.z_axis_min, model.config.z_axis_max),
            log_x=model.config.x_axis_log_scale,
            log_y=model.config.y_axis_log_scale,
            log_z=model.config.z_axis_log_scale,
            running_ymin=model.config.show_min_y_axis_line,
            running_ymax=model.config.show_max_y_axis_line,
            running_ymean=model.config.show_avg_y_axis_line,
            legend_template=model.config.legend_template,
            gradient=gradient,
            font_size=model.config.font_size,
            regression=model.config.show_linear_regression,
            layout=Layout._from_model(model.layout),
        )
        obj._id = model.id
        obj._is_auto = model.is_auto
        return obj


@dataclass(config=dataclass_config, repr=False)
class BarPlot(Panel):
    """
    A panel object that shows a 2D bar plot.

    Attributes:
        title (Optional[str]): The text that appears at the top of the plot.
        metrics (LList[MetricType]): orientation Literal["v", "h"]: The orientation of the bar plot.
            Set to either vertical ("v") or horizontal ("h"). Defaults to horizontal ("h").
        range_x (Tuple[float | None, float | None]): Tuple that specifies the range of the x-axis.
        title_x (Optional[str]): The label of the x-axis.
        title_y (Optional[str]): The label of the y-axis.
        groupby (Optional[Union[str, Config, Metric]]): Group runs by a key. A bare
            string or `wr.Metric(...)` names a run-level attribute (e.g. "Group");
            `wr.Config(...)` names a config key. A bare string matching an
            attribute name resolves to the attribute, not a config key.
        groupby_aggfunc (Optional[GroupAgg]): Aggregate runs with specified
            function. Options include "mean", "min", "max", "median", "sum", "samples", or `None`.
        groupby_rangefunc (Optional[GroupArea]):  Group runs based on a range. Options
            include "minmax", "stddev", "stderr", "none", "samples", or `None`.
        max_runs_to_show (Optional[int]): The maximum number of runs to show on the plot.
        max_bars_to_show (Optional[int]): The maximum number of bars to show on the bar plot.
        custom_expressions (Optional[LList[str]]): A list of custom expressions to be used in the bar plot.
        legend_template (Optional[str]): The template for the legend.
        font_size( Optional[FontSize]): The size of the line plot's font.
            Options include "small", "medium", "large", "auto", or `None`.
        line_titles (Optional[dict]): The titles of the lines. The keys are the line names and the values are the titles.
        line_colors (Optional[dict]): The colors of the lines. The keys are the line names and the values are the colors.
        aggregate (Optional[bool]): If set to `True`, aggregate the data.
    """

    title: Optional[str] = None
    metrics: LList[MetricType] = Field(default_factory=list)
    orientation: Literal["v", "h"] = "h"
    range_x: Range = Field(default_factory=lambda: (None, None))
    title_x: Optional[str] = None
    title_y: Optional[str] = None
    groupby: Optional[Union[str, Config, Metric]] = None
    groupby_aggfunc: Optional[GroupAgg] = None
    groupby_rangefunc: Optional[GroupArea] = None
    max_runs_to_show: Optional[int] = None
    max_bars_to_show: Optional[int] = None
    custom_expressions: Optional[LList[str]] = None
    legend_template: Optional[str] = None
    font_size: Optional[FontSize] = None
    line_titles: Optional[dict] = None
    line_colors: Optional[dict] = None
    aggregate: Optional[bool] = None

    def _to_model(self):
        return internal.BarPlot(
            config=internal.BarPlotConfig(
                chart_title=self.title,
                metrics=[_metric_to_backend(name) for name in _listify(self.metrics)],
                vertical=self.orientation == "v",
                x_axis_min=self.range_x[0],
                x_axis_max=self.range_x[1],
                x_axis_title=self.title_x,
                y_axis_title=self.title_y,
                group_by=_metric_to_backend_groupby(self.groupby),
                group_agg=self.groupby_aggfunc,
                group_area=self.groupby_rangefunc,
                limit=self.max_runs_to_show,
                bar_limit=self.max_bars_to_show,
                expressions=self.custom_expressions,
                legend_template=self.legend_template,
                font_size=self.font_size,
                override_series_titles=self.line_titles,
                override_colors=_normalize_color_overrides(self.line_colors),
                aggregate=self.groupby not in (None, "None") or self.aggregate,
            ),
            layout=self.layout._to_model(),
            id=self._id,
            is_auto=self._is_auto,
        )

    @classmethod
    def _from_model(cls, model: internal.BarPlot):
        obj = cls(
            title=model.config.chart_title,
            metrics=[_metric_to_frontend(name) for name in model.config.metrics],
            orientation="v" if model.config.vertical else "h",
            range_x=(model.config.x_axis_min, model.config.x_axis_max),
            title_x=model.config.x_axis_title,
            title_y=model.config.y_axis_title,
            groupby=_metric_to_frontend_groupby(model.config.group_by),
            groupby_aggfunc=model.config.group_agg,
            groupby_rangefunc=model.config.group_area,
            max_runs_to_show=model.config.limit,
            max_bars_to_show=model.config.bar_limit,
            custom_expressions=model.config.expressions,
            legend_template=model.config.legend_template,
            font_size=model.config.font_size,
            line_titles=model.config.override_series_titles,
            line_colors=model.config.override_colors,
            aggregate=model.config.aggregate,
            layout=Layout._from_model(model.layout),
        )
        obj._id = model.id
        obj._is_auto = model.is_auto
        return obj


@dataclass(config=dataclass_config, repr=False)
class ScalarChart(Panel):
    """
    A panel object that shows a scalar chart.

    Attributes:
        title (Optional[str]): The text that appears at the top of the plot.
        metric (MetricType): The name of a metric logged to your W&B project that the
            report pulls information from.
        groupby_aggfunc (Optional[GroupAgg]): Aggregate runs with specified
            function. Options include "mean", "min", "max", "median", "sum", "samples", or `None`.
        groupby_rangefunc (Optional[GroupArea]):  Group runs based on a range. Options
            include "minmax", "stddev", "stderr", "none", "samples", or `None`.
        custom_expressions (Optional[LList[str]]): A list of custom expressions to be used in the scalar chart.
        legend_template (Optional[str]): The template for the legend.
        font_size Optional[FontSize]: The size of the line plot's font.
            Options include "small", "medium", "large", "auto", or `None`.

    """

    title: Optional[str] = None
    metric: MetricType = ""
    groupby_aggfunc: Optional[GroupAgg] = None
    groupby_rangefunc: Optional[GroupArea] = None
    custom_expressions: Optional[LList[str]] = None
    legend_template: Optional[str] = None
    font_size: Optional[FontSize] = None

    def _to_model(self):
        return internal.ScalarChart(
            config=internal.ScalarChartConfig(
                chart_title=self.title,
                metrics=[_metric_to_backend(self.metric)],
                group_agg=self.groupby_aggfunc,
                group_area=self.groupby_rangefunc,
                expressions=self.custom_expressions,
                legend_template=self.legend_template,
                font_size=self.font_size,
            ),
            layout=self.layout._to_model(),
            id=self._id,
            is_auto=self._is_auto,
        )

    @classmethod
    def _from_model(cls, model: internal.ScatterPlot):
        obj = cls(
            title=model.config.chart_title,
            metric=_metric_to_frontend(model.config.metrics[0]),
            groupby_aggfunc=model.config.group_agg,
            groupby_rangefunc=model.config.group_area,
            custom_expressions=model.config.expressions,
            legend_template=model.config.legend_template,
            font_size=model.config.font_size,
            layout=Layout._from_model(model.layout),
        )
        obj._id = model.id
        obj._is_auto = model.is_auto
        return obj


@dataclass(config=dataclass_config, repr=False)
class CodeComparer(Panel):
    """
    A panel object that compares the code between two different runs.

    Attributes:
        diff (Literal['split', 'unified']): How to display code differences.
            Options include "split" and "unified".
    """

    diff: CodeCompareDiff = "split"

    def _to_model(self):
        return internal.CodeComparer(
            config=internal.CodeComparerConfig(diff=self.diff),
            layout=self.layout._to_model(),
            id=self._id,
            is_auto=self._is_auto,
        )

    @classmethod
    def _from_model(cls, model: internal.ScatterPlot):
        obj = cls(
            diff=model.config.diff,
            layout=Layout._from_model(model.layout),
        )
        obj._id = model.id
        obj._is_auto = model.is_auto
        return obj


@dataclass(config=dataclass_config, repr=False)
class ParallelCoordinatesPlotColumn(Base):
    """
    A column within a parallel coordinates plot.  The order of `metric`s specified
    determine the order of the parallel axis (x-axis) in the parallel coordinates plot.

    Attributes:
        metric (str | Config | SummaryMetric): The name of the
            metric logged to your W&B project that the report pulls information from.
        display_name (Optional[str]): The name of the metric
        inverted (Optional[bool]): Whether to invert the metric.
        log (Optional[bool]): Whether to apply a log transformation to the metric.
    """

    metric: SummaryOrConfigOnlyMetric
    display_name: Optional[str] = None
    inverted: Optional[bool] = None
    log: Optional[bool] = None

    def _to_model(self):
        return internal.Column(
            accessor=_metric_to_backend_pc(self.metric),
            display_name=self.display_name,
            inverted=self.inverted,
            log=self.log,
        )

    @classmethod
    def _from_model(cls, model: internal.Column):
        obj = cls(
            metric=_metric_to_frontend_pc(model.accessor),
            display_name=model.display_name,
            inverted=model.inverted,
            log=model.log,
        )
        return obj


@dataclass(config=dataclass_config, repr=False)
class ParallelCoordinatesPlot(Panel):
    """
    A panel object that shows a parallel coordinates plot.

    Attributes:
        columns (LList[ParallelCoordinatesPlotColumn]): A list of one
            or more `ParallelCoordinatesPlotColumn` objects.
        title (Optional[str]): The text that appears at the top of the plot.
        gradient (Optional[LList[GradientPoint]]): A list of gradient points.
        font_size (Optional[FontSize]): The size of the line plot's font.
            Options include "small", "medium", "large", "auto", or `None`.
    """

    columns: LList[ParallelCoordinatesPlotColumn] = Field(default_factory=list)
    title: Optional[str] = None
    gradient: Optional[LList[GradientPoint]] = None
    font_size: Optional[FontSize] = None

    def _to_model(self):
        gradient = self.gradient
        if gradient is not None:
            gradient = [x._to_model() for x in self.gradient]

        return internal.ParallelCoordinatesPlot(
            config=internal.ParallelCoordinatesPlotConfig(
                chart_title=self.title,
                columns=[c._to_model() for c in self.columns],
                custom_gradient=gradient,
                font_size=self.font_size,
            ),
            layout=self.layout._to_model(),
            id=self._id,
            is_auto=self._is_auto,
        )

    @classmethod
    def _from_model(cls, model: internal.ScatterPlot):
        gradient = model.config.custom_gradient
        if gradient is not None:
            gradient = [GradientPoint._from_model(x) for x in gradient]

        obj = cls(
            columns=[
                ParallelCoordinatesPlotColumn._from_model(c)
                for c in model.config.columns
            ],
            title=model.config.chart_title,
            gradient=gradient,
            font_size=model.config.font_size,
            layout=Layout._from_model(model.layout),
        )
        obj._id = model.id
        obj._is_auto = model.is_auto
        return obj


@dataclass(config=dataclass_config, repr=False)
class ParameterImportancePlot(Panel):
    """
    A panel that shows how important each hyperparameter
    is in predicting the chosen metric.

    Attributes:
        with_respect_to (str): The metric you want to compare the
            parameter importance against. Common metrics might include the loss, accuracy,
            and so forth. The metric you specify must be logged within the project
            that the report pulls information from.
    """

    with_respect_to: str = ""

    def _to_model(self):
        return internal.ParameterImportancePlot(
            config=internal.ParameterImportancePlotConfig(
                target_key=self.with_respect_to
            ),
            layout=self.layout._to_model(),
            id=self._id,
            is_auto=self._is_auto,
        )

    @classmethod
    def _from_model(cls, model: internal.ScatterPlot):
        obj = cls(
            with_respect_to=model.config.target_key,
            layout=Layout._from_model(model.layout),
        )
        obj._id = model.id
        obj._is_auto = model.is_auto

        return obj


@dataclass(config=dataclass_config, repr=False)
class RunComparer(Panel):
    """
    A panel that compares metrics across different runs from
    the project the report pulls information from.

    Attributes:
        diff_only (Optional[Literal["split", `True`]]): Display only the
            difference across runs in a project. You can toggle this feature on and off in the W&B Report UI.
    """

    diff_only: Optional[Literal["split", True]] = None

    def _to_model(self):
        return internal.RunComparer(
            config=internal.RunComparerConfig(diff_only=self.diff_only),
            layout=self.layout._to_model(),
            id=self._id,
            is_auto=self._is_auto,
        )

    @classmethod
    def _from_model(cls, model: internal.ScatterPlot):
        obj = cls(
            diff_only=model.config.diff_only,
            layout=Layout._from_model(model.layout),
        )
        obj._id = model.id
        obj._is_auto = model.is_auto

        return obj


@dataclass(config=dataclass_config, repr=False)
class MediaBrowser(Panel):
    """
    A panel that displays media files in a gallery or grid layout.

    Attributes:
        title (Optional[str]): The title of the panel.
        num_columns (Optional[int]): The number of columns in the grid.
        media_keys (LList[str]): A list of media keys that correspond to the media files.
        mode (Optional[Literal["gallery", "grid"]]): The display mode for the panel.
            If not specified, will be inferred from the axes provided. Required if both
            gallery_axis and grid axes are specified.
        gallery_axis (Optional[Literal["step", "index", "run"]]): The field to use for the axis in gallery mode.
        grid_x_axis (Optional[Literal["step", "index", "run"]]): The field to use for the x-axis in grid mode.
        grid_y_axis (Optional[Literal["step", "index", "run"]]): The field to use for the y-axis in grid mode.
    """

    title: Optional[str] = None
    num_columns: Optional[int] = None
    media_keys: LList[str] = Field(default_factory=list)
    mode: Optional[Literal["gallery", "grid"]] = None
    gallery_axis: Optional[Literal["step", "index", "run"]] = None
    grid_x_axis: Optional[Literal["step", "index", "run"]] = None
    grid_y_axis: Optional[Literal["step", "index", "run"]] = None

    def _to_model(self):
        gallery_settings = None
        grid_settings = None
        mode = self.mode

        has_gallery_axis = self.gallery_axis is not None
        has_grid_axis = self.grid_x_axis is not None or self.grid_y_axis is not None

        # Validate that mode is specified if both gallery and grid axes are provided
        if has_gallery_axis and has_grid_axis and mode is None:
            raise ValueError(
                "Must specify 'mode' parameter when both gallery_axis and grid axes "
                "(grid_x_axis/grid_y_axis) are provided. Set mode='gallery' or mode='grid'."
            )

        if self.gallery_axis is not None:
            gallery_settings = internal.GallerySettings(axis=self.gallery_axis)
            if mode is None:
                mode = "gallery"

        if self.grid_x_axis is not None or self.grid_y_axis is not None:
            grid_settings = internal.GridSettings(
                x_axis=self.grid_x_axis,
                y_axis=self.grid_y_axis,
            )
            if mode is None:
                mode = "grid"

        return internal.MediaBrowser(
            config=internal.MediaBrowserConfig(
                chart_title=self.title,
                column_count=self.num_columns,
                media_keys=self.media_keys,
                mode=mode,
                gallery_settings=gallery_settings,
                grid_settings=grid_settings,
            ),
            layout=self.layout._to_model(),
            id=self._id,
            is_auto=self._is_auto,
        )

    @classmethod
    def _from_model(cls, model: internal.MediaBrowser):
        gallery_axis = None
        grid_x_axis = None
        grid_y_axis = None

        if model.config.gallery_settings:
            gallery_axis = model.config.gallery_settings.axis

        if model.config.grid_settings:
            grid_x_axis = model.config.grid_settings.x_axis
            grid_y_axis = model.config.grid_settings.y_axis

        obj = cls(
            title=model.config.chart_title,
            num_columns=model.config.column_count,
            media_keys=model.config.media_keys,
            mode=model.config.mode,
            gallery_axis=gallery_axis,
            grid_x_axis=grid_x_axis,
            grid_y_axis=grid_y_axis,
            layout=Layout._from_model(model.layout),
        )
        obj._id = model.id
        obj._is_auto = model.is_auto

        return obj


@dataclass(config=dataclass_config, repr=False)
class MarkdownPanel(Panel):
    """
    A panel that renders markdown.

    Attributes:
        markdown (str): The text you want to appear in the markdown panel.
    """

    markdown: str = ""

    def _to_model(self):
        return internal.MarkdownPanel(
            config=internal.MarkdownPanelConfig(value=self.markdown),
            layout=self.layout._to_model(),
            id=self._id,
            is_auto=self._is_auto,
        )

    @classmethod
    def _from_model(cls, model: internal.ScatterPlot):
        obj = cls(
            markdown=model.config.value,
            layout=Layout._from_model(model.layout),
        )
        obj._id = model.id
        obj._is_auto = model.is_auto

        return obj


@dataclass(config=dataclass_config, repr=False)
class CustomChart(Panel):
    """
    A panel that shows a custom chart. The chart is defined by a weave query.

    Attributes:
        query (dict): The query that defines the custom chart. The key is the name of the field, and the value is the query.
        chart_name (str): The title of the custom chart.
        chart_fields (dict): Key-value pairs that define the axis of the
            plot. Where the key is the label, and the value is the metric.
        chart_strings (dict): Key-value pairs that define the strings in the chart.

    """

    # Custom chart configs should look exactly like they do in the UI.  Please check the query carefully!
    query: dict = Field(default_factory=dict)
    chart_name: str = Field(default_factory=str)
    chart_fields: dict = Field(default_factory=dict)
    chart_strings: dict = Field(default_factory=dict)

    @classmethod
    def from_table(
        cls, table_name: str, chart_fields: dict = None, chart_strings: dict = None
    ):
        """
        Create a custom chart from a table.

        Arguments:
            table_name (str): The name of the table.
            chart_fields (dict): The fields to display in the chart.
            chart_strings (dict): The strings to display in the chart.
        """
        return cls(
            query={"summaryTable": {"tableKey": table_name}},
            chart_fields=chart_fields,
            chart_strings=chart_strings,
        )

    def _to_model(self):
        def dict_to_fields(d):
            fields = []
            for k, v in d.items():
                if k in ("runSets", "limit"):
                    continue
                if isinstance(v, dict) and len(v) > 0:
                    field = internal.QueryField(
                        name=k, args=dict_to_fields(v), fields=[]
                    )
                elif isinstance(v, dict) and len(v) == 0 or v is None:
                    field = internal.QueryField(name=k, fields=[])
                else:
                    field = internal.QueryField(name=k, value=v)
                fields.append(field)
            return fields

        d = {**self.query}
        d.setdefault("id", [])
        d.setdefault("name", [])

        _query = [
            internal.QueryField(
                name="runSets",
                args=[
                    internal.QueryField(name="runSets", value=r"${runSets}"),
                    internal.QueryField(name="limit", value=500),
                ],
                fields=dict_to_fields(d),
            )
        ]
        user_query = internal.UserQuery(query_fields=_query)

        return internal.Vega2(
            config=internal.Vega2Config(
                user_query=user_query,
                panel_def_id=self.chart_name,
                field_settings=self.chart_fields,
                string_settings=self.chart_strings,
            ),
            layout=self.layout._to_model(),
            id=self._id,
            is_auto=self._is_auto,
        )

    @classmethod
    def _from_model(cls, model: internal.Vega2):
        def fields_to_dict(fields):
            d = {}
            for field in fields:
                if field.args:
                    for arg in field.args:
                        d[arg.name] = arg.value

                if field.fields:
                    for subfield in field.fields:
                        if subfield.args is not None:
                            d[subfield.name] = fields_to_dict(subfield.args)
                        else:
                            d[subfield.name] = subfield.value

                d[field.name] = field.value

            return d

        query = fields_to_dict(model.config.user_query.query_fields)

        obj = cls(
            query=query,
            chart_name=model.config.panel_def_id,
            chart_fields=model.config.field_settings,
            chart_strings=model.config.string_settings,
            layout=Layout._from_model(model.layout),
        )
        obj._id = model.id
        obj._is_auto = model.is_auto
        return obj


@dataclass(config=ConfigDict(validate_assignment=True, extra="forbid", slots=True))
@dataclass(config=ConfigDict(validate_assignment=True, extra="allow", slots=True))
class UnknownPanel(Base):
    """
    INTERNAL: This class is not for public use.
    """

    def __repr__(self) -> str:
        class_name = self.__class__.__name__
        attributes = ", ".join(
            f"{key}={value!r}" for key, value in self.__dict__.items()
        )
        return f"{class_name}({attributes})"

    def _to_model(self):
        d = self.__dict__
        return internal.UnknownPanel.model_validate(d)

    @classmethod
    def _from_model(cls, model: internal.UnknownPanel):
        d = model.model_dump()
        return cls(**d)


@dataclass(config=ConfigDict(validate_assignment=True, extra="forbid", slots=True))
class WeavePanel(Panel):
    """
    An empty query panel that can be used to display custom content using queries.

    The term "Weave" in the API name does not refer to
    the W&B Weave toolkit used for tracking and evaluating LLM.
    """

    config: dict = Field(default_factory=dict)

    def _to_model(self):
        return internal.WeavePanel(
            config=self.config,
            layout=self.layout._to_model(),
            id=self._id,
            is_auto=self._is_auto,
        )

    @classmethod
    def _from_model(cls, model: internal.WeavePanel):
        obj = cls(config=model.config)
        obj._id = model.id
        obj._is_auto = model.is_auto
        return obj


@dataclass(config=dataclass_config)
class WeavePanelSummaryTable(Panel):
    """
    A panel that shows a W&B Table, pandas DataFrame,
    plot, or other value logged to W&B. The query takes the form of

    ```python
    runs.summary['value']
    ```

    The term "Weave" in the API name does not refer to
    the W&B Weave toolkit used for tracking and evaluating LLM.

    Attributes:
        table_name (str): The name of the table, DataFrame, plot, or value.
        layout (Layout): The layout configuration for the panel, including position and size.
            Inherited from the Panel base class. Use to adjust width (w) and height (h).

    Example:
        Create a report with a summary table panel that displays a table with custom dimensions:

        ```python
        import wandb_workspaces.reports as wr

        report = wr.Report(
            project="my-project",
            entity="my-entity",
            title="Summary Table Report"
        )

        report.blocks = [
            wr.PanelGrid(
                runsets=[wr.Runset(project="my-project")],
                panels=[
                    wr.WeavePanelSummaryTable(
                        table_name="my-table-name",
                        layout=wr.Layout(w=24, h=20)
                    )
                ]
            )
        ]

        report.save()
        ```

        The layout parameters control panel dimensions:
        - w (width): Width in grid units (default: 8, max: 24)
        - h (height): Height in grid units (default: 6)
        - x (x-position): Horizontal position in grid (default: 0)
        - y (y-position): Vertical position in grid (default: 0)

    """

    # TODO: Replace with actual weave panels when ready
    table_name: str = Field(..., kw_only=True)

    def _to_model(self):
        return internal.WeavePanel(
            config={
                "panel2Config": {
                    "exp": {
                        "nodeType": "output",
                        "type": {
                            "type": "tagged",
                            "tag": {
                                "type": "tagged",
                                "tag": {
                                    "type": "typedDict",
                                    "propertyTypes": {
                                        "entityName": "string",
                                        "projectName": "string",
                                    },
                                },
                                "value": {
                                    "type": "typedDict",
                                    "propertyTypes": {
                                        "project": "project",
                                        "filter": "string",
                                        "order": "string",
                                    },
                                },
                            },
                            "value": {
                                "type": "list",
                                "objectType": {
                                    "type": "tagged",
                                    "tag": {
                                        "type": "typedDict",
                                        "propertyTypes": {"run": "run"},
                                    },
                                    "value": {
                                        "type": "union",
                                        "members": [
                                            {
                                                "type": "file",
                                                "extension": "json",
                                                "wbObjectType": {
                                                    "type": "table",
                                                    "columnTypes": {},
                                                },
                                            },
                                            "none",
                                        ],
                                    },
                                },
                                "maxLength": 50,
                            },
                        },
                        "fromOp": {
                            "name": "pick",
                            "inputs": {
                                "obj": {
                                    "nodeType": "output",
                                    "type": {
                                        "type": "tagged",
                                        "tag": {
                                            "type": "tagged",
                                            "tag": {
                                                "type": "typedDict",
                                                "propertyTypes": {
                                                    "entityName": "string",
                                                    "projectName": "string",
                                                },
                                            },
                                            "value": {
                                                "type": "typedDict",
                                                "propertyTypes": {
                                                    "project": "project",
                                                    "filter": "string",
                                                    "order": "string",
                                                },
                                            },
                                        },
                                        "value": {
                                            "type": "list",
                                            "objectType": {
                                                "type": "tagged",
                                                "tag": {
                                                    "type": "typedDict",
                                                    "propertyTypes": {"run": "run"},
                                                },
                                                "value": {
                                                    "type": "union",
                                                    "members": [
                                                        {
                                                            "type": "typedDict",
                                                            "propertyTypes": {
                                                                "_wandb": {
                                                                    "type": "typedDict",
                                                                    "propertyTypes": {
                                                                        "runtime": "number"
                                                                    },
                                                                }
                                                            },
                                                        },
                                                        {
                                                            "type": "typedDict",
                                                            "propertyTypes": {
                                                                "_step": "number",
                                                                "table": {
                                                                    "type": "file",
                                                                    "extension": "json",
                                                                    "wbObjectType": {
                                                                        "type": "table",
                                                                        "columnTypes": {},
                                                                    },
                                                                },
                                                                "_wandb": {
                                                                    "type": "typedDict",
                                                                    "propertyTypes": {
                                                                        "runtime": "number"
                                                                    },
                                                                },
                                                                "_runtime": "number",
                                                                "_timestamp": "number",
                                                            },
                                                        },
                                                    ],
                                                },
                                            },
                                            "maxLength": 50,
                                        },
                                    },
                                    "fromOp": {
                                        "name": "run-summary",
                                        "inputs": {
                                            "run": {
                                                "nodeType": "var",
                                                "type": {
                                                    "type": "tagged",
                                                    "tag": {
                                                        "type": "tagged",
                                                        "tag": {
                                                            "type": "typedDict",
                                                            "propertyTypes": {
                                                                "entityName": "string",
                                                                "projectName": "string",
                                                            },
                                                        },
                                                        "value": {
                                                            "type": "typedDict",
                                                            "propertyTypes": {
                                                                "project": "project",
                                                                "filter": "string",
                                                                "order": "string",
                                                            },
                                                        },
                                                    },
                                                    "value": {
                                                        "type": "list",
                                                        "objectType": "run",
                                                        "maxLength": 50,
                                                    },
                                                },
                                                "varName": "runs",
                                            }
                                        },
                                    },
                                },
                                "key": {
                                    "nodeType": "const",
                                    "type": "string",
                                    "val": self.table_name,
                                },
                            },
                        },
                        "__userInput": True,
                    }
                }
            },
            layout=self.layout._to_model(),
            id=self._id,
            is_auto=self._is_auto,
        )

    @classmethod
    def _from_model(cls, model: internal.WeavePanel):
        inputs = internal._get_weave_panel_inputs(model.config)
        table_name = inputs["key"]["val"]
        obj = cls(table_name=table_name)
        obj._id = model.id
        obj._is_auto = model.is_auto
        return obj


@dataclass(config=dataclass_config)
class WeavePanelArtifactVersionedFile(Panel):
    """
    A panel that shows a versioned file logged to a W&B artifact.

    ```python
    project('entity', 'project').artifactVersion('name', 'version').file('file-name')
    ```

    The term "Weave" in the API name does not refer to
    the W&B Weave toolkit used for tracking and evaluating LLM.

    Attributes:
        artifact (str): The name of the artifact to retrieve.
        version (str): The version of the artifact to retrieve.
        file (str): The name of the file stored in the artifact to retrieve.
    """

    # TODO: Replace with actual weave panels when ready
    artifact: str = Field(..., kw_only=True)
    version: str = Field(..., kw_only=True)
    file: str = Field(..., kw_only=True)

    def _to_model(self):
        return internal.WeavePanel(
            config={
                "panel2Config": {
                    "exp": {
                        "nodeType": "output",
                        "type": {
                            "type": "tagged",
                            "tag": {
                                "type": "tagged",
                                "tag": {
                                    "type": "typedDict",
                                    "propertyTypes": {
                                        "entityName": "string",
                                        "projectName": "string",
                                    },
                                },
                                "value": {
                                    "type": "typedDict",
                                    "propertyTypes": {
                                        "project": "project",
                                        "artifactName": "string",
                                        "artifactVersionAlias": "string",
                                    },
                                },
                            },
                            "value": {
                                "type": "file",
                                "extension": "json",
                                "wbObjectType": {"type": "table", "columnTypes": {}},
                            },
                        },
                        "fromOp": {
                            "name": "artifactVersion-file",
                            "inputs": {
                                "artifactVersion": {
                                    "nodeType": "output",
                                    "type": {
                                        "type": "tagged",
                                        "tag": {
                                            "type": "tagged",
                                            "tag": {
                                                "type": "typedDict",
                                                "propertyTypes": {
                                                    "entityName": "string",
                                                    "projectName": "string",
                                                },
                                            },
                                            "value": {
                                                "type": "typedDict",
                                                "propertyTypes": {
                                                    "project": "project",
                                                    "artifactName": "string",
                                                    "artifactVersionAlias": "string",
                                                },
                                            },
                                        },
                                        "value": "artifactVersion",
                                    },
                                    "fromOp": {
                                        "name": "project-artifactVersion",
                                        "inputs": {
                                            "project": {
                                                "nodeType": "var",
                                                "type": {
                                                    "type": "tagged",
                                                    "tag": {
                                                        "type": "typedDict",
                                                        "propertyTypes": {
                                                            "entityName": "string",
                                                            "projectName": "string",
                                                        },
                                                    },
                                                    "value": "project",
                                                },
                                                "varName": "project",
                                            },
                                            "artifactName": {
                                                "nodeType": "const",
                                                "type": "string",
                                                "val": self.artifact,
                                            },
                                            "artifactVersionAlias": {
                                                "nodeType": "const",
                                                "type": "string",
                                                "val": self.version,
                                            },
                                        },
                                    },
                                },
                                "path": {
                                    "nodeType": "const",
                                    "type": "string",
                                    "val": self.file,
                                },
                            },
                        },
                        "__userInput": True,
                    }
                }
            },
            layout=self.layout._to_model(),
            id=self._id,
            is_auto=self._is_auto,
        )

    @classmethod
    def _from_model(cls, model: internal.WeavePanel):
        inputs = internal._get_weave_panel_inputs(model.config)
        artifact = inputs["artifactVersion"]["fromOp"]["inputs"]["artifactName"]["val"]
        version = inputs["artifactVersion"]["fromOp"]["inputs"]["artifactVersionAlias"][
            "val"
        ]
        file = inputs["path"]["val"]
        obj = cls(artifact=artifact, version=version, file=file)
        obj._id = model.id
        obj._is_auto = model.is_auto
        return obj


@dataclass(config=dataclass_config)
class WeavePanelArtifact(WeavePanel):
    """
    A panel that shows an artifact logged to W&B.

    The term "Weave" in the API name does not refer to
    the W&B Weave toolkit used for tracking and evaluating LLM.

    Attributes:
        artifact (str): The name of the artifact to retrieve.
        tab Literal["overview", "metadata", "usage", "files", "lineage"]: The tab to display in the artifact panel.
    """

    # TODO: Replace with actual weave panels when ready
    artifact: str = Field(...)
    tab: Literal["overview", "metadata", "usage", "files", "lineage"] = "overview"

    def _to_model(self):
        return internal.WeavePanel(
            config={
                "panel2Config": {
                    "exp": {
                        "nodeType": "output",
                        "type": {
                            "type": "tagged",
                            "tag": {
                                "type": "tagged",
                                "tag": {
                                    "type": "typedDict",
                                    "propertyTypes": {
                                        "entityName": "string",
                                        "projectName": "string",
                                    },
                                },
                                "value": {
                                    "type": "typedDict",
                                    "propertyTypes": {
                                        "project": "project",
                                        "artifactName": "string",
                                    },
                                },
                            },
                            "value": "artifact",
                        },
                        "fromOp": {
                            "name": "project-artifact",
                            "inputs": {
                                "project": {
                                    "nodeType": "var",
                                    "type": {
                                        "type": "tagged",
                                        "tag": {
                                            "type": "typedDict",
                                            "propertyTypes": {
                                                "entityName": "string",
                                                "projectName": "string",
                                            },
                                        },
                                        "value": "project",
                                    },
                                    "varName": "project",
                                },
                                "artifactName": {
                                    "nodeType": "const",
                                    "type": "string",
                                    "val": self.artifact,
                                },
                            },
                        },
                        "__userInput": True,
                    },
                    "panelInputType": {
                        "type": "tagged",
                        "tag": {
                            "type": "tagged",
                            "tag": {
                                "type": "typedDict",
                                "propertyTypes": {
                                    "entityName": "string",
                                    "projectName": "string",
                                },
                            },
                            "value": {
                                "type": "typedDict",
                                "propertyTypes": {
                                    "project": "project",
                                    "artifactName": "string",
                                },
                            },
                        },
                        "value": "artifact",
                    },
                    "panelConfig": {
                        "tabConfigs": {"overview": {"selectedTab": self.tab}}
                    },
                }
            },
            layout=self.layout._to_model(),
            id=self._id,
            is_auto=self._is_auto,
        )

    @classmethod
    def _from_model(cls, model: internal.WeavePanel):
        inputs = internal._get_weave_panel_inputs(model.config)
        artifact = inputs["artifactName"]["val"]
        tab = model.config["panel2Config"]["panelConfig"]["tabConfigs"]["overview"].get(
            "selectedTab", "overview"
        )
        obj = cls(artifact=artifact, tab=tab)
        obj._id = model.id
        obj._is_auto = model.is_auto
        return obj


@dataclass(config=dataclass_config, repr=False)
class Report(Base):
    """
    An object that represents a W&B Report. Use the returned object's `blocks` attribute to customize your report.
    Report objects do not automatically save. Use the `save()` method to persists changes.

    Attributes:
        project (str): The name of the W&B project you want to load in.
            The project specified appears in the report's URL.
        entity (str): The W&B entity that owns the report.
            The entity appears in the report's URL.
        title (str): The title of the report. The title
            appears at the top of the report as an H1 heading.
        description (str): A description of the report.
            The description appears underneath the report's title.
        blocks (LList[BlockTypes]): A list of one or more HTML tags,
            plots, grids, runsets, and more.
        width (Literal['readable', 'fixed', 'fluid']): The width of the report. Options include 'readable', 'fixed', 'fluid'.
    """

    project: str
    entity: str = Field(default_factory=lambda: _get_api().default_entity)
    title: str = Field("Untitled Report", max_length=128)
    description: str = ""
    blocks: LList[BlockTypes] = Field(default_factory=list)
    width: ReportWidth = "readable"

    id: str = Field(default_factory=lambda: "", init=False, repr=False, kw_only=True)
    _discussion_threads: list = Field(default_factory=list, init=False, repr=False)
    _panel_settings: dict = Field(default_factory=dict, init=False, repr=False)
    _authors: LList[Dict] = Field(default_factory=list, init=False, repr=False)
    _created_at: Optional[datetime] = Field(
        default_factory=lambda: None, init=False, repr=False
    )
    _updated_at: Optional[datetime] = Field(
        default_factory=lambda: None, init=False, repr=False
    )

    def _to_model(self):
        blocks = self.blocks
        if len(blocks) > 0 and blocks[0] != P():
            blocks = [P()] + blocks

        if len(blocks) > 0 and blocks[-1] != P():
            blocks = blocks + [P()]

        if not blocks:
            blocks = [P(), P()]

        return internal.ReportViewspec(
            display_name=self.title,
            description=self.description,
            project=internal.Project(name=self.project, entity_name=self.entity),
            id=self.id,
            created_at=self._created_at,
            updated_at=self._updated_at,
            spec=internal.Spec(
                panel_settings=self._panel_settings,
                blocks=[b._to_model() for b in blocks],
                width=self.width,
                authors=self._authors,
                discussion_threads=self._discussion_threads,
            ),
        )

    @classmethod
    def _from_model(cls, model: internal.ReportViewspec):
        blocks = model.spec.blocks

        if blocks and blocks[0] == internal.Paragraph():
            blocks = blocks[1:]

        if blocks and blocks[-1] == internal.Paragraph():
            blocks = blocks[:-1]

        obj = cls(
            title=model.display_name,
            description=model.description,
            entity=model.project.entity_name,
            project=model.project.name,
            blocks=[_lookup(b) for b in blocks],
        )
        obj.id = model.id
        obj._discussion_threads = model.spec.discussion_threads
        obj._panel_settings = model.spec.panel_settings
        obj._authors = model.spec.authors
        obj._created_at = model.created_at
        obj._updated_at = model.updated_at

        return obj

    @property
    def url(self):
        """
        The URL where the report is hosted. The report URL consists of
        `https://wandb.ai/{entity}/{project_name}/reports/`. Where `{entity}`
        and `{project_name}` consists of the entity that the report belongs
        to and the name of the project, respectively.
        """
        if self.id == "":
            raise AttributeError("save report or explicitly pass `id` to get a url")

        base = urlparse(get_app_url(_get_api()))

        title = self.title.replace(" ", "-")

        scheme = base.scheme
        netloc = base.netloc
        # The app URL can carry a path of its own, as in
        # https://forge.coreweave.com/wandb.  Report pages live under it.
        app_path = base.path.rstrip("/")
        path = f"{app_path}/{self.entity}/{self.project}/reports/{title}--{self.id}"
        params = ""
        query = ""
        fragment = ""

        return urlunparse((scheme, netloc, path, params, query, fragment))

    def save(self, draft: bool = False, clone: bool = False):
        """Persists changes made to a report object."""
        model = self._to_model()

        # create project if not exists
        projects = _get_api().projects(self.entity)
        is_new_project = True
        for p in projects:
            if p.name == self.project:
                is_new_project = False
                break

        if is_new_project:
            _get_api().create_project(self.project, self.entity)

        r = execute_graphql(
            _get_api(),
            gql.upsert_view,
            {
                "id": None if clone or not model.id else model.id,
                "name": (
                    internal._generate_name() if clone or not model.name else model.name
                ),
                "entityName": model.project.entity_name,
                "projectName": model.project.name,
                "description": model.description,
                "displayName": model.display_name,
                "type": "runs/draft" if draft else "runs",
                "spec": model.spec.model_dump_json(by_alias=True, exclude_none=True),
            },
        )

        viewspec = r["upsertView"]["view"]
        new_model = internal.ReportViewspec.model_validate(viewspec)
        self.id = new_model.id

        wandb.termlog(f"Saved report to: {self.url}")
        return self

    def _build_share_url(self, token: str) -> str:
        """Build the magic link URL from the report URL and an access token."""
        base = self.url
        separator = "&" if "?" in base else "?"
        return f"{base}{separator}accessToken={quote(token, safe='')}"

    def _share_link_projects(self) -> LList[Dict[str, str]]:
        """Return the projects that an anonymous report viewer must be able to read."""
        projects: Dict[Tuple[str, str], Dict[str, str]] = {}

        def add_project(entity_name: str, project_name: str) -> None:
            if entity_name and project_name:
                projects[(entity_name, project_name)] = {
                    "entityName": entity_name,
                    "projectName": project_name,
                }

        def visit_blocks(blocks: Iterable[BlockTypes]) -> None:
            for block in blocks:
                if isinstance(block, PanelGrid):
                    for runset in block.runsets:
                        add_project(runset.entity, runset.project)

                if isinstance(block, Heading):
                    collapsed_blocks = getattr(block, "collapsed_blocks", None)
                    if collapsed_blocks:
                        visit_blocks(collapsed_blocks)

        add_project(self.entity, self.project)
        visit_blocks(self.blocks)
        return list(projects.values())

    def _update_share_link_projects(
        self, token: str, projects: LList[Dict[str, str]]
    ) -> None:
        """Synchronize an existing public access token with the report's projects."""
        r = execute_graphql(
            _get_api(),
            gql.update_access_token_projects,
            {"token": token, "projects": projects},
        )
        if not r["updateAccessTokenProjects"]["success"]:
            raise RuntimeError("failed to update access token projects")

    def get_share_url(self) -> Optional[str]:
        """Fetch the magic link URL for this report, or None if sharing is not enabled.

        Makes a network call to check for active access tokens. Returns the
        report URL with an access token appended, allowing anyone with the link
        to view the report even if the project is private.
        """
        if not self.id:
            raise ValueError("save report or explicitly pass `id` to get a share url")

        token = self._get_active_share_token()
        if token is None:
            return None
        return self._build_share_url(token)

    def enable_share_link(self) -> str:
        """Enable "anyone with link can view" sharing for this report.

        Creates a public access token for the report. If a share link already
        exists, refreshes its project access and returns the existing link.

        Returns:
            str: The magic link URL that can be shared.
        """
        if not self.id:
            raise ValueError("save report before enabling share link")

        existing_tokens = self._get_active_share_token_objects()
        if existing_tokens:
            existing = existing_tokens[0]
            desired_projects = self._share_link_projects()
            current_scope = {
                (project["entityName"], project["name"])
                for project in existing["projects"]
            }
            desired_scope = {
                (project["entityName"], project["projectName"])
                for project in desired_projects
            }
            if current_scope != desired_scope:
                self._update_share_link_projects(existing["token"], desired_projects)
            url = self._build_share_url(existing["token"])
            wandb.termlog("Share link already active.")
            return url

        r = execute_graphql(
            _get_api(),
            gql.create_access_token,
            {
                "viewId": self.id,
                "projects": self._share_link_projects(),
            },
        )
        token = r["createAccessToken"]["accessToken"]["token"]
        wandb.termlog("Share link enabled.")
        return self._build_share_url(token)

    def disable_share_link(self) -> bool:
        """Disable the "anyone with link can view" share link for this report.

        Revokes all active public access tokens for the report.

        Returns:
            bool: True if link(s) were revoked, False if no active link existed.
        """
        if not self.id:
            raise ValueError("save report before disabling share link")

        tokens = self._get_active_share_tokens()
        if not tokens:
            wandb.termlog("No active share link to disable.")
            return False

        all_success = True
        for token in tokens:
            r = execute_graphql(
                _get_api(),
                gql.revoke_access_token,
                {"token": token},
            )
            if not r["revokeAccessToken"]["success"]:
                all_success = False

        if all_success:
            wandb.termlog("Share link disabled.")
        else:
            wandb.termwarn("Failed to disable one or more share links.")
        return all_success

    def _get_active_share_token(self) -> Optional[str]:
        """Return the token string for the first active PUBLIC access token, or None."""
        tokens = self._get_active_share_tokens()
        return tokens[0] if tokens else None

    def _get_active_share_tokens(self) -> LList[str]:
        """Return all active PUBLIC access token strings."""
        return [token["token"] for token in self._get_active_share_token_objects()]

    def _get_active_share_token_objects(self) -> LList[Dict[str, Any]]:
        """Return all active PUBLIC access token objects."""
        r = execute_graphql(
            _get_api(),
            gql.view_access_tokens,
            {"reportId": self.id},
        )
        view = r.get("view")
        if not view:
            return []
        return [
            t
            for t in view["accessTokens"]
            if t["type"] == "PUBLIC" and t.get("revokedAt") is None
        ]

    def delete(self) -> bool:
        """Delete this report from W&B.

        This will also delete any draft views that reference this report.

        Returns:
            bool: ``True`` if the delete operation was acknowledged as
            successful by the backend, ``False`` otherwise.
        """
        if self.id == "":
            raise AttributeError(
                "Cannot delete a report that has not been saved or does not have an id."
            )

        response = execute_graphql(
            _get_api(),
            gql.delete_view,
            {
                "id": self.id,
                "deleteDrafts": True,
            },
        )

        result = response.get("deleteView", {})
        success = result.get("success", False)

        if success:
            wandb.termlog(f"Deleted report: {self.id}")
        else:
            wandb.termwarn(
                "Failed to delete report – backend returned unsuccessful status."
            )

        return success

    @classmethod
    def from_url(cls, url: str, *, as_model: bool = False):
        """
        Load in the report into current environment. Pass in the URL where the report is hosted.

        Arguments:
            url (str): The URL where the report is hosted.
            as_model (bool): If True, return the model object instead of the Report object.
                By default, set to `False`.
        """
        vs = _url_to_viewspec(url)
        model = internal.ReportViewspec.model_validate(vs)
        if as_model:
            return model
        return cls._from_model(model)

    def to_html(self, height: int = 1024, hidden: bool = False) -> str:
        """
        Generate HTML containing an iframe displaying this report. Commonly
        used to within a Python notebook.

        Arguments:
            height (int): Height of the iframe.
            hidden (bool): If True, hide the iframe. Default set to `False`.
        """
        try:
            url = self.url + "?jupyter=true"
            style = f"border:none;width:100%;height:{height}px;"
            prefix = ""
            if hidden:
                style += "display:none;"
                prefix = wandb.sdk.lib.ipython.toggle_button("report")
            return prefix + f"<iframe src={url!r} style={style!r}></iframe>"
        except AttributeError:
            wandb.termlog("HTML repr will be available after you save the report!")

    def _repr_html_(self) -> str:
        return self.to_html()


def _get_api():
    try:
        return wandb.Api()
    except wandb.errors.UsageError as e:
        raise Exception("not logged in to W&B, try `wandb login --relogin`") from e


def _url_to_viewspec(url):
    report_id = _url_to_report_id(url)
    r = execute_graphql(_get_api(), gql.view_report, {"reportId": report_id})
    viewspec = r["view"]

    # The spec field is a JSON string, we need to parse it, strip refs, and re-serialize
    if "spec" in viewspec and isinstance(viewspec["spec"], str):
        import json

        spec_dict = json.loads(viewspec["spec"])
        _strip_refs(spec_dict)
        viewspec["spec"] = json.dumps(spec_dict)

    # Also strip refs from other fields in viewspec
    _strip_refs(viewspec)

    return viewspec


def _strip_refs(obj):
    """
    Recursively remove ref objects from the viewspec in place.

    These are temporary values from the frontend that should not be persisted.
    This function modifies the input object in place.

    Args:
        obj: The object to process (dict, list, or any other type)
    """
    if isinstance(obj, dict):
        # Helper function to check if a value is a valid ref object
        def is_valid_ref(value):
            """Check if value is a ref object with viewID, type, and id properties"""
            if isinstance(value, dict):
                return (
                    "viewID" in value
                    and isinstance(value.get("viewID"), str)
                    and "type" in value
                    and isinstance(value.get("type"), str)
                    and "id" in value
                    and isinstance(value.get("id"), str)
                )
            elif isinstance(value, list):
                # For lists, check if all items are valid ref objects
                return all(is_valid_ref(item) for item in value) if value else False
            return False

        # Collect keys to remove (can't modify dict while iterating)
        keys_to_remove = []
        for key, value in obj.items():
            if (key == "ref" or key.endswith(("Ref", "Refs"))) and is_valid_ref(value):
                keys_to_remove.append(key)

        # Remove the collected keys
        for key in keys_to_remove:
            del obj[key]

        # Recursively process remaining values
        for value in obj.values():
            _strip_refs(value)

    elif isinstance(obj, list):
        # Process each item in the list
        for item in obj:
            _strip_refs(item)

    # For other types (strings, numbers, etc.), no action needed


def _url_to_report_id(url):
    segments = [segment for segment in urlparse(url).path.split("/") if segment]

    name = None
    for i in range(len(segments) - 2, 1, -1):
        if segments[i] == "reports":
            name = segments[i + 1]
            break
    if name is None:
        raise ValueError(f"Attempted to parse invalid report URL: {url}")

    # Use rfind to find the last occurrence of '--'
    separator_position = name.rfind("--")
    if separator_position == -1:
        raise ValueError("Attempted to parse invalid View ID: no separator found")

    # Split at the last '--'
    # title = name[:separator_position]  # Not used, commenting out to fix ruff warning
    report_id = name[separator_position + 2 :]  # +2 to skip the '--'
    if not report_id:
        raise ValueError("Attempted to parse invalid View ID: no ID after separator")

    # Add correct base64 padding: calculate the number of '=' needed
    pad = (4 - (len(report_id) % 4)) % 4
    padded_report_id = report_id + ("=" * pad)
    try:
        # Validate the padded report ID by attempting to decode it
        decoded = base64.b64decode(padded_report_id)
    except Exception as e:
        raise ValueError("Attempted to parse invalid View ID") from e

    # Re-encode to standard base64 string (which will include proper padding)
    report_id = base64.b64encode(decoded).decode("utf-8")
    return report_id


def _lookup(block):
    cls = block_mapping.get(block.__class__, UnknownBlock)

    if cls is UnknownBlock:
        block_type = getattr(block, "type", "unknown")
        wandb.termwarn(f"Unsupported block type: {block_type}")
        return UnknownBlock._from_model(block)

    if cls is WeaveBlock:
        for weave_cls in defined_weave_blocks:
            try:
                return weave_cls._from_model(block)
            except Exception:
                continue
        # If none of the specific WeaveBlock types worked, treat as unknown
        wandb.termwarn(f"Unsupported WeaveBlock configuration: {block.type}")
        return UnknownBlock._from_model(block)

    return cls._from_model(block)


def _should_show_attr(k, v):
    if k.startswith("_"):
        return False
    if k == "id":
        return False
    if v is None:
        return False
    if isinstance(v, Iterable) and not isinstance(v, (str, bytes, bytearray)):
        return not all(x is None for x in v)
    # ignore the default layout
    if isinstance(v, Layout) and v.x == 0 and v.y == 0 and v.w == 8 and v.h == 6:
        return False
    return True


def _listify(x):
    if isinstance(x, Iterable):
        return list(x)
    return [x]


def _lookup_panel(panel):
    cls = panel_mapping.get(panel.__class__, UnknownPanel)

    if cls is UnknownPanel:
        # Try both camelCase (from API) and snake_case (from Pydantic)
        panel_type = getattr(panel, "view_type", None) or getattr(
            panel, "viewType", "unknown"
        )
        wandb.termwarn(f"Unsupported panel type: {panel_type}")

    if cls is WeavePanel:
        # TODO the more panels that get defined, the more of a need there is to either
        # sort the `defined_weave_panels` list by specificity or add additional logic
        # to select the proper panel.
        #
        # Currently, WeaveSummaryTablePanel, WeavePanelArtifactVersionedFile, and
        # WeavePanelArtifact have unique keys from inputs, so this logic still works.
        for weave_cls in defined_weave_panels:
            try:
                return weave_cls._from_model(panel)
            except Exception:
                continue

    return cls._from_model(panel)


def _load_spec_from_url(url, as_model=False):
    import json

    vs = _url_to_viewspec(url)
    spec = vs["spec"]
    if as_model:
        return internal.Spec.model_validate_json(spec)
    return json.loads(spec)


defined_weave_panels = [
    WeavePanelSummaryTable,
    WeavePanelArtifactVersionedFile,
    WeavePanelArtifact,
]

PanelTypes = Union[
    LinePlot,
    ScatterPlot,
    ScalarChart,
    BarPlot,
    CodeComparer,
    ParallelCoordinatesPlot,
    ParameterImportancePlot,
    RunComparer,
    MediaBrowser,
    MarkdownPanel,
    CustomChart,
    WeavePanel,
    WeavePanelSummaryTable,
    WeavePanelArtifactVersionedFile,
    WeavePanelArtifact,
    UnknownPanel,
]

panel_mapping = {
    internal.LinePlot: LinePlot,
    internal.ScatterPlot: ScatterPlot,
    internal.BarPlot: BarPlot,
    internal.ScalarChart: ScalarChart,
    internal.CodeComparer: CodeComparer,
    internal.ParallelCoordinatesPlot: ParallelCoordinatesPlot,
    internal.ParameterImportancePlot: ParameterImportancePlot,
    internal.RunComparer: RunComparer,
    internal.Vega2: CustomChart,
    internal.MediaBrowser: MediaBrowser,
    internal.MarkdownPanel: MarkdownPanel,
    internal.WeavePanel: WeavePanel,
}


def _text_to_internal_children(text_field):
    text = text_field
    if text == []:
        text = ""
    # if isinstance(text, str):
    if not isinstance(text, list):
        text = [text]

    texts = []
    for x in text:
        t = None
        if isinstance(x, str):
            t = internal.Text(text=x)
        elif isinstance(x, TextWithInlineComments):
            t = internal.Text(text=x.text, inline_comments=x._inline_comments)
        elif isinstance(x, Link):
            txt = x.text
            if isinstance(txt, str):
                children = [internal.Text(text=txt)]
            elif isinstance(txt, TextWithInlineComments):
                children = [
                    internal.Text(text=txt.text, inline_comments=txt._inline_comments)
                ]
            t = internal.InlineLink(url=x.url, children=children)
        elif isinstance(x, InlineLatex):
            t = internal.InlineLatex(content=x.text)
        elif isinstance(x, InlineCode):
            t = internal.Text(text=x.text, inline_code=True)
        texts.append(t)
    if not all(isinstance(x, str) for x in texts):
        pass
    return texts


def _generate_thing(x):
    if isinstance(x, internal.Paragraph):
        return _internal_children_to_text(x.children)
    elif isinstance(x, internal.Text):
        if x.inline_code:
            return InlineCode(x.text)
        elif x.inline_comments:
            return TextWithInlineComments(
                text=x.text, _inline_comments=x.inline_comments
            )
        return x.text
    elif isinstance(x, internal.InlineLink):
        text_obj = x.children[0]
        if text_obj.inline_comments:
            text = TextWithInlineComments(
                text=text_obj.text, _inline_comments=text_obj.inline_comments
            )
        else:
            text = text_obj.text
        return Link(url=x.url, text=text)
    elif isinstance(x, internal.InlineLatex):
        return InlineLatex(text=x.content)


def _internal_children_to_text(children):
    pieces = []
    for x in children:
        t = _generate_thing(x)
        if isinstance(t, list):
            for x in t:
                pieces.append(x)
        else:
            pieces.append(t)

    if not pieces:
        return ""

    if len(pieces) == 1 and isinstance(pieces[0], str):
        return pieces[0]

    if len(pieces) == 3 and pieces[0] == "" and pieces[-1] == "":
        return pieces[1]

    if len(pieces) >= 3 and pieces[0] == "" and pieces[-1] == "":
        return pieces[1:-1]

    if all(x == "" for x in pieces):
        return ""

    return pieces


def _resolve_collisions(panels: LList[Panel], x_max: int = 24):
    for i, p1 in enumerate(panels):
        for p2 in panels[i + 1 :]:
            l1, l2 = p1.layout, p2.layout

            if _collides(p1, p2):
                # Handle layout that might be a dict (for UnknownPanel)
                if isinstance(l1, dict):
                    l1_x, l1_y, l1_w, l1_h = (
                        l1.get("x", 0),
                        l1.get("y", 0),
                        l1.get("w", 0),
                        l1.get("h", 0),
                    )
                else:
                    l1_x, l1_y, l1_w, l1_h = l1.x, l1.y, l1.w, l1.h

                if isinstance(l2, dict):
                    l2_x, l2_y, l2_w, _ = (
                        l2.get("x", 0),
                        l2.get("y", 0),
                        l2.get("w", 0),
                        l2.get("h", 0),
                    )
                else:
                    l2_x, l2_y, l2_w, _ = l2.x, l2.y, l2.w, l2.h

                x = l1_x + l1_w - l2_x
                y = l1_y + l1_h - l2_y

                if l2_x + l2_w + x <= x_max:
                    if isinstance(l2, dict):
                        l2["x"] = l2_x + x
                    else:
                        l2.x += x
                else:
                    if isinstance(l2, dict):
                        l2["y"] = l2_y + y
                        l2["x"] = 0
                    else:
                        l2.y += y
                        l2.x = 0
    return panels


def _collides(p1: Panel, p2: Panel) -> bool:
    l1, l2 = p1.layout, p2.layout

    # Check if panels are the same by ID (if available)
    p1_id = getattr(p1, "_id", None)
    p2_id = getattr(p2, "_id", None)

    # Handle layout that might be a dict (for UnknownPanel)
    if isinstance(l1, dict):
        l1_x, l1_y, l1_w, l1_h = (
            l1.get("x", 0),
            l1.get("y", 0),
            l1.get("w", 0),
            l1.get("h", 0),
        )
    else:
        l1_x, l1_y, l1_w, l1_h = l1.x, l1.y, l1.w, l1.h

    if isinstance(l2, dict):
        l2_x, l2_y, l2_w, l2_h = (
            l2.get("x", 0),
            l2.get("y", 0),
            l2.get("w", 0),
            l2.get("h", 0),
        )
    else:
        l2_x, l2_y, l2_w, l2_h = l2.x, l2.y, l2.w, l2.h

    if (
        (p1_id is not None and p2_id is not None and p1_id == p2_id)
        or (l1_x + l1_w <= l2_x)
        or (l1_x >= l2_w + l2_x)
        or (l1_y + l1_h <= l2_y)
        or (l1_y >= l2_y + l2_h)
    ):
        return False

    return True


def _drop_invalid_run_colors(colors: Dict[Any, Any]) -> Dict[Any, Any]:
    valid = {}
    for key, color in colors.items():
        if not isinstance(color, str) or is_valid_color(color):
            valid[key] = color
        else:
            wandb.termwarn(f"Omitting run color for {key!r}; {color!r} is not a color.")
    return valid


def _normalize_color_overrides(
    colors: Optional[Dict[str, Any]],
) -> Optional[Dict[str, Any]]:
    """Normalize color overrides to the frontend's expected format.

    The frontend expects ``{color: str, transparentColor: str}`` objects.
    For convenience the SDK accepts plain color strings (e.g. ``"#ff0000"``)
    and expands them here.  Already-expanded dicts are passed through.
    """
    if colors is None:
        return None
    result = {}
    for key, val in colors.items():
        if isinstance(val, str):
            if not is_valid_color(val):
                wandb.termwarn(
                    f"Omitting line color for {key!r}; {val!r} is not a color."
                )
                continue
            result[key] = {
                "color": val,
                "transparentColor": transparent_color(val) or val,
            }
        else:
            result[key] = val
    return result


def _metric_to_backend(x: Optional[MetricType]):
    if x is None:
        return x
    if isinstance(x, str):  # Same as Metric
        return expr.to_backend_name(x)
    if isinstance(x, Metric):
        name = x.name
        return expr.to_backend_name(name)
    if isinstance(x, Config):
        name, *rest = x.name.split(".")
        rest = "." + ".".join(rest) if rest else ""
        return f"config.{name}.value{rest}"
    if isinstance(x, SummaryMetric):
        name = x.name
        return f"summary_metrics.{name}"
    raise Exception("Unexpected metric type")


def _metric_to_frontend(x: str):
    if x is None:
        return x
    if x.startswith("config.") and ".value" in x:
        name = x.replace("config.", "").replace(".value", "")
        return Config(name)

    summary_metrics_keys = ["summary_metrics.", "summary."]
    for k in summary_metrics_keys:
        if x.startswith(k):
            name = x.replace(k, "")
            return SummaryMetric(name)

    name = expr.to_frontend_name(x)
    return Metric(name)


def _metric_to_backend_pc(x: Optional[SummaryOrConfigOnlyMetric]):
    if x is None:
        return x
    # Accept explicit run section prefix ("run.") or treat Metric instances as run metrics.
    if isinstance(x, str):
        # If the user explicitly specified a run attribute, e.g. "run.createdAt",
        # strip the prefix and map the name to its backend representation.
        if x.startswith("run."):
            name = x.split("run.", 1)[1]
            backend_name = expr.to_backend_name(name)
            return f"run:{backend_name}"
        # Otherwise, assume summary metric (legacy behaviour)
        name = x
        return f"summary:{name}"
    if isinstance(x, Metric):
        # Run-level metric – convert to backend name (handles FE ⇄ BE mapping, e.g. "CreatedTimestamp" → "createdAt")
        name = x.name
        backend_name = expr.to_backend_name(name)
        return f"run:{backend_name}"
    if isinstance(x, Config):
        name, *rest = x.name.split(".")
        rest = "." + ".".join(rest) if rest else ""
        return f"config:{name}.value{rest}"
    if isinstance(x, SummaryMetric):
        name = x.name
        return f"summary:{name}"
    raise Exception("Unexpected metric type")


def _metric_to_frontend_pc(x: str):
    if x is None:
        return x
    if x.startswith("config:") and ".value" in x:
        name = x.replace("config:", "")
        value_idx = name.find(".value")
        if value_idx != -1:
            prefix = name[:value_idx]
            suffix = name[value_idx + 6 :]  # Skip ".value"
            full_name = prefix + suffix
            return Config(full_name)
    if x.startswith("c::"):
        name = x.replace("c::", "")
        return Config(name)
    if x.startswith("summary:"):
        name = x.replace("summary:", "")
        return SummaryMetric(name)
    if x.startswith("run:"):
        name = x.replace("run:", "")
        backend_name = expr.to_frontend_name(name)
        return Metric(backend_name)

    name = expr.to_frontend_name(x)
    return Metric(name)


def _metric_to_backend_panel_grid(x: Optional[MetricType]):
    if isinstance(x, (str, Config)):
        name, *rest = (x if isinstance(x, str) else x.name).split(".")
        rest = "." + ".".join(rest) if rest else ""
        return f"config:{name}.value{rest}"
    return _metric_to_backend(x)


def _metric_to_frontend_panel_grid(x: str):
    if x.startswith("config:") and ".value" in x:
        name = x.replace("config:", "").replace(".value", "")
        return Config(name)
    return _metric_to_frontend(x)


def _metric_to_backend_groupby(
    val: Optional[Union[str, "Config", "Metric"]],
) -> Optional[str]:
    """
    Normalise a group-by key into the string the backend expects.

    Run-level attributes (``Group``, ``Sweep``, ``State``, ...) are addressed by
    their backend name with NO ``.value`` suffix, mirroring how
    ``expr.groupby_str_to_key`` handles Runset grouping. Without this, grouping a
    panel by ``"Group"`` serialized to ``"Group.value"``, which the frontend
    could not resolve and rendered as a single collapsed ``"Group: -"`` bar.

    Otherwise the key is assumed to be a config (hyperparameter) key: nested dict
    config gets ``.value`` inserted after the first segment. If ``.value``
    already appears anywhere in the path, the value is returned as-is; this
    allows users to pass the exact backend key for flat dotted config keys (see
    ambiguity note in ``expr.groupby_str_to_key`` for details).

    A bare string matching a run-level attribute name (any key in
    ``expr.FE_METRIC_NAME_MAP``) resolves to that attribute, not a config key;
    use ``wr.Config("State")`` for a config key of the same name.

    Accepts
    --------
    1. wr.Config("epochs")              ➔ "epochs.value"
    2. "config.epochs" / "config.a.b"   ➔ "epochs.value" / "a.value.b"
    3. "epochs" / "a.b"                 ➔ "epochs.value" / "a.value.b"
    4. "a.b.value"                      ➔ "a.b.value"  (pass-through)
    5. "a.value.b"                      ➔ "a.value.b"  (pass-through)
    6. "Group" / "Sweep" / "State"      ➔ "group" / "sweep" / "state"
    7. wr.Metric("Group")               ➔ "group"  (explicit run attribute)
    """
    if val in (None, "None"):
        return val

    # 1) wr.Metric is an explicit run-section key: return its backend name, no
    #    ".value" (that envelope is config-only). Counterpart to wr.Config.
    if isinstance(val, Metric):
        return expr.to_backend_name(val.name)

    # 2) wr.Config / a "config." prefix explicitly marks a config key, so don't
    #    treat it as a run attribute even if the name collides with one.
    explicit_config = False
    if isinstance(val, Config):
        val = val.name
        explicit_config = True
    elif val.startswith("config."):
        val = val.split("config.", 1)[1]
        explicit_config = True

    # 3) bare run-level attributes map to their backend name with no ".value"
    #    suffix (the same path expr.groupby_str_to_key uses for Runset grouping).
    if not explicit_config and val in expr.FE_METRIC_NAME_MAP:
        return expr.to_backend_name(val)

    segments = val.split(".")

    # 4) if ".value" is already present anywhere, the user has provided the
    #    exact backend key — pass through as-is.
    #    Note: this means a config key literally named "value" (e.g.
    #    wandb.config.settings = {"value": 123} -> backend key
    #    "settings.value.value") would need to be specified in full by the user.
    #    See the ambiguity note in expr.groupby_str_to_key for details.
    if "value" in segments:
        return val

    first, *rest = segments
    rest_path = "." + ".".join(rest) if rest else ""
    return f"{first}.value{rest_path}"


def _metric_to_frontend_groupby(val: Optional[str]):
    """
    Convert the backend form back into a user-friendly object.
        "epochs.value"   ➔ Config("epochs")
        "a.value.b"      ➔ Config("a.b")
        "a.b.value"      ➔ Config("a.b")
        "group"          ➔ "Group"   (known run-level attribute)
    Handles both nested-dict format (``.value`` after first segment) and
    flat-key format (``.value`` at the end). A path without ``.value`` is a
    run-section key: a known run attribute maps back to its plain frontend name
    (e.g. "group" ➔ "Group"); any other name is returned as a ``Metric``, since
    a bare string there would re-serialize down the config ".value" path.
    """
    if val in (None, "None") or not isinstance(val, str):
        return val

    parts = val.split(".")
    if "value" not in parts:
        # Run-section key: known run attributes round-trip as their plain
        # frontend name; anything else must stay a Metric to round-trip.
        if val in expr.FE_METRIC_NAME_MAP.inv:
            return expr.to_frontend_name(val)
        return Metric(val)

    # Strip the "value" segment wherever it appears and reconstruct the path
    path_parts = [p for p in parts if p != "value"]
    path = ".".join(path_parts)
    return Config(path)


def _get_rs_by_name(runsets, name):
    for rs in runsets:
        if rs.name == name:
            return rs


def _get_rs_by_id(runsets, id):
    for rs in runsets:
        if rs._id == id:
            return rs


def _to_color_dict(custom_run_colors, runsets):
    d = {}
    for k, v in custom_run_colors.items():
        if isinstance(k, RunsetGroup):
            rs = _get_rs_by_name(runsets, k.runset_name)
            if not rs:
                continue
            id = rs._id
            kvs = []
            for keys in k.keys:
                kk = _metric_to_backend_panel_grid(keys.key)
                vv = keys.value
                kv = f"{kk}:{vv}"
                kvs.append(kv)
            linked = "-".join(kvs)
            key = f"{id}-{linked}"
        else:
            key = k
        d[key] = v

    return d


def _from_color_dict(d, runsets):
    d2 = {}
    for k, v in d.items():
        id, *backend_parts = k.split("-")

        # Only treat as RunsetGroup format if all backend parts contain ':'
        # Plain string keys (like run IDs) may contain dashes but won't have colons
        if backend_parts and all(":" in part for part in backend_parts):
            groups = []
            for part in backend_parts:
                key, value = part.rsplit(":", 1)
                kkey = _metric_to_frontend_panel_grid(key)
                group = RunsetGroupKey(kkey, value)
                groups.append(group)
            rs = _get_rs_by_id(runsets, id)
            # If runset not found (e.g., during migration), preserve the original key
            if rs is None:
                new_key = k
            else:
                rg = RunsetGroup(runset_name=rs.name, keys=groups)
                new_key = rg
        else:
            new_key = k
        d2[new_key] = v
    return d2
