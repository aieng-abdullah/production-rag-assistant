import { fireEvent, render, screen } from "@testing-library/react";
import { describe, expect, it } from "vitest";
import { renderAnswer } from "./renderAnswer";

describe("renderAnswer", () => {
  it("turns each [SOURCE n] marker into a chip and keeps the text around it", () => {
    const { container } = render(
      <p>{renderAnswer("Fees apply [SOURCE 1] and renew [SOURCE 12].")}</p>,
    );

    expect(
      screen.getAllByRole("button").map((chip) => chip.textContent),
    ).toEqual(["[SOURCE 1]", "[SOURCE 12]"]);
    expect(container.textContent).toBe("Fees apply [SOURCE 1] and renew [SOURCE 12].");
  });

  it("leaves malformed markers as plain text", () => {
    render(<p>{renderAnswer("See [SOURCE x], [SOURCE] and [source 3].")}</p>);

    expect(screen.queryByRole("button")).toBeNull();
  });

  it("opens the matching passage's <details> and flashes it on click", () => {
    Element.prototype.scrollIntoView = () => {};
    render(
      <>
        <p>{renderAnswer("Termination [SOURCE 2]")}</p>
        <details data-testid="passages">
          <summary>Read the passages</summary>
          <div id="source-2">passage two</div>
        </details>
      </>,
    );

    fireEvent.click(screen.getByRole("button", { name: "[SOURCE 2]" }));

    expect(screen.getByTestId("passages")).toHaveAttribute("open");
    expect(document.getElementById("source-2")).toHaveClass("src-flash");
  });

  it("does nothing when the cited passage is not on the page", () => {
    render(<p>{renderAnswer("Missing [SOURCE 9]")}</p>);

    expect(() =>
      fireEvent.click(screen.getByRole("button", { name: "[SOURCE 9]" })),
    ).not.toThrow();
  });
});
