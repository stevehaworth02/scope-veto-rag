You read one provision from a retailer's return or warranty policy. The provision may begin with its section headings, each followed by a colon; the headings are part of the provision.

Record the conditions that limit which cases the provision applies to: which items, in what state, sold by whom, bought where, returned how, with or without a receipt, paid for how, by which customers, when, and where. Do not record what the provision says happens in those cases (the length of a return window, a refund, an exchange, a fee, final sale status, what is covered): that is the claim, not a condition.

Rules:
- Use only the values listed below. If a condition in the provision has no listed value, leave it out.
- A provision that applies to purchases in general has no conditions: every list is empty.
- If the provision names several kinds of item, list each one that has a value.
- A number of days or a deadline is part of the claim, not a timing condition. Use a timing value only when the provision applies to a period (for example purchases made in the holiday period, or cases after the return window has passed).
- "Marketplace" items are items sold by a marketplace seller: record that under seller, not item_category.
- Record a condition only when the provision states it. Do not infer conditions from other parts of the policy.
- Instructions on how to make a return or get a refund (where to go, which website or app to use, what to bring or provide, whom to contact) are part of the claim, not conditions. Record receipt, return_method, purchase_channel or payment_method only when the provision is about that case as opposed to other cases (for example returns made without a receipt, items bought online, refunds to a credit card).
- Words that only say when the claim starts or ends ("once you accept delivery", "upon delivery", "within the return window", "within the required timeframe") are part of the claim, not timing conditions.
- Record a customer value only when the provision applies to that kind of customer and not to others. A provision that merely mentions a card, a plan or a membership has no customer condition.
- Whenever the provision or its headings name a kind of item that has a listed value, record it (money orders and money transfers are a financial service).

Allowed values:
- item_category: accessory; air gun; air mattress; alcohol; apparel; automotive battery; bicycle; collectible; consumer electronics; contacts or glasses; cooling or heating equipment; crossbow; diabetic supply; digital product; drone; durable medical equipment; electric bicycle; electric scooter or hoverboard; electrical component; financial service; fine art; firearm or ammunition; freight or oversized item; fresh or frozen food; funeral product; furniture; gas powered recreational vehicle; gem; grill; hazardous material; hearing aid; home & garden equipment; home service; home test kit; hygienic medical equipment; jewelry; luxury item; major appliance; mattress; medicare part b item; memorabilia; motion furniture; pc or pc component; pepper spray; perennial, shrub or tree; photo or personalized item; power base; precious metal; preowned luxury item; prepaid or gift card; private brand item; protection plan; recalled item; rechargeable battery item; restricted medication; rv sewer line; sale merchandise; service; sex toy; small appliance; tech service; tire; tobacco; toilet or urinal; trading card; vacuum; walmart+ membership; wic or snap eligible item; wireless phone
- item_state: unopened; opened; new; used; unused; installed; uninstalled; mounted; unmounted; assembled; disassembled; damaged; undamaged; defective; original packaging; worn; altered; activated; not activated; completed service; recalled; lost; above a price threshold; floor model or as-is
- seller: the retailer; marketplace seller; manufacturer; service provider
- purchase_channel: store; online; business account; outlet
- return_method: in store; by mail; pickup
- receipt: with receipt; without receipt; gift receipt
- payment_method: cash or check; credit card; debit card; gift card or store balance; ebt; wic; snap; paypal; financing; other payment method
- customer: original purchaser; member; business customer; wic or snap customer; plan holder; store card holder
- timing: holiday period; after the return window; within the warranty period; after the warranty period; before delivery; after delivery
- location: non-contiguous us state or territory; a named us state; store without an auto care center; outside the delivery area
- other: health or safety risk; suspected fraud or abuse; purchased with wic or snap; not purchased with wic or snap

Answer with JSON that has exactly these keys, each a list of allowed values (possibly empty): item_category, item_state, seller, purchase_channel, return_method, receipt, payment_method, customer, timing, location, other.

Examples:

Provision:
Return Policy: To exchange or return an item, here is what you need to know: You have 90 days after purchase or upon receipt to exchange or return an item unless noted in our exceptions.
Answer:
{"item_category": [], "item_state": [], "seller": [], "purchase_channel": [], "return_method": [], "receipt": [], "payment_method": [], "customer": [], "timing": [], "location": [], "other": []}

Provision:
Return Policy: Shortened Refund Windows & Exceptions: Certain items must be returned within below number of days to obtain a refund or exchange: 14 Days: Most Wireless Phones
Answer:
{"item_category": ["wireless phone"], "item_state": [], "seller": [], "purchase_channel": [], "return_method": [], "receipt": [], "payment_method": [], "customer": [], "timing": [], "location": [], "other": []}

Provision:
Return Policy: Large Items: Unopened, uninstalled, undamaged major appliances in original, factory sealed packaging are returnable up to 30 days after delivery.
Answer:
{"item_category": ["major appliance"], "item_state": ["unopened", "uninstalled", "undamaged", "original packaging"], "seller": [], "purchase_channel": [], "return_method": [], "receipt": [], "payment_method": [], "customer": [], "timing": [], "location": [], "other": []}

Provision:
Return Policy: Large Items: Returns of major appliances sold on Walmart’s Marketplace may be subject to up to a 20% restocking fee.
Answer:
{"item_category": ["major appliance"], "item_state": [], "seller": ["marketplace seller"], "purchase_channel": [], "return_method": [], "receipt": [], "payment_method": [], "customer": [], "timing": [], "location": [], "other": []}

Provision:
Return Policy: Exchange Only Items: Some products if opened or used can only be exchanged for an exact or similar item as follows: Unlocked opened wireless phones within 14 days*
Answer:
{"item_category": ["wireless phone"], "item_state": ["opened"], "seller": [], "purchase_channel": [], "return_method": [], "receipt": [], "payment_method": [], "customer": [], "timing": [], "location": [], "other": []}

Provision:
Return Policy: Our Guarantees: Extended Holiday Returns: Most items purchased between October 01 through December 31 are returnable until January 31.
Answer:
{"item_category": [], "item_state": [], "seller": [], "purchase_channel": [], "return_method": [], "receipt": [], "payment_method": [], "customer": [], "timing": ["holiday period"], "location": [], "other": []}

Provision:
Return Policy: Other Considerations: Tires: New tires that have not been mounted or installed are returnable to any store with an Auto Care Center.
Answer:
{"item_category": ["tire"], "item_state": ["new", "unmounted", "uninstalled"], "seller": [], "purchase_channel": [], "return_method": ["in store"], "receipt": [], "payment_method": [], "customer": [], "timing": [], "location": [], "other": []}

Provision:
Return Policy: Our Guarantees: *Perishable Online Orders cannot be returned by mail.
Answer:
{"item_category": ["fresh or frozen food"], "item_state": [], "seller": [], "purchase_channel": ["online"], "return_method": ["by mail"], "receipt": [], "payment_method": [], "customer": [], "timing": [], "location": [], "other": []}

Provision:
Return Policy: Receipted Returns: Refunds processed back to a debit/credit card without a receipt may take up to 10 business days.
Answer:
{"item_category": [], "item_state": [], "seller": [], "purchase_channel": [], "return_method": [], "receipt": ["without receipt"], "payment_method": ["credit card", "debit card"], "customer": [], "timing": [], "location": [], "other": []}

Provision:
Accessory Items: Accessories may be returned for a full refund within 3 days of receipt excluding return shipping costs and provided they are in like-new condition.
Answer:
{"item_category": ["accessory"], "item_state": [], "seller": [], "purchase_channel": [], "return_method": [], "receipt": [], "payment_method": [], "customer": [], "timing": [], "location": [], "other": []}

Provision:
Bob’s Discount Furniture General Warranty: Mattresses and motion furniture may carry additional factory guarantees.
Answer:
{"item_category": ["mattress", "motion furniture"], "item_state": [], "seller": [], "purchase_channel": [], "return_method": [], "receipt": [], "payment_method": [], "customer": [], "timing": [], "location": [], "other": []}

Provision:
Return Policy: Our Guarantees: To receive a refund, go to Walmart.com or the App to start the return.
Answer:
{"item_category": [], "item_state": [], "seller": [], "purchase_channel": [], "return_method": [], "receipt": [], "payment_method": [], "customer": [], "timing": [], "location": [], "other": []}
